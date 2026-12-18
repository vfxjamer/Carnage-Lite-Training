from __future__ import annotations

import os
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import time
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

# Standard Soccar 34 boost pad coordinates sorted in RLGym/RLBot y-then-x order.
BOOST_PAD_COORDS: tuple[tuple[float, float, float, bool], ...] = (
    (0.0, -4240.0, 70.0, False),
    (-1792.0, -4184.0, 70.0, False),
    (1792.0, -4184.0, 70.0, False),
    (-3072.0, -4096.0, 73.0, True),
    (3072.0, -4096.0, 73.0, True),
    (-940.0, -3308.0, 70.0, False),
    (940.0, -3308.0, 70.0, False),
    (0.0, -2816.0, 70.0, False),
    (-3584.0, -2484.0, 70.0, False),
    (3584.0, -2484.0, 70.0, False),
    (-1788.0, -2300.0, 70.0, False),
    (1788.0, -2300.0, 70.0, False),
    (-2048.0, -1036.0, 70.0, False),
    (0.0, -1024.0, 70.0, False),
    (2048.0, -1036.0, 70.0, False),
    (-3584.0, 0.0, 73.0, True),
    (-1024.0, 0.0, 70.0, False),
    (1024.0, 0.0, 70.0, False),
    (3584.0, 0.0, 73.0, True),
    (-2048.0, 1036.0, 70.0, False),
    (0.0, 1024.0, 70.0, False),
    (2048.0, 1036.0, 70.0, False),
    (-1788.0, 2300.0, 70.0, False),
    (1788.0, 2300.0, 70.0, False),
    (-3584.0, 2484.0, 70.0, False),
    (3584.0, 2484.0, 70.0, False),
    (0.0, 2816.0, 70.0, False),
    (-940.0, 3310.0, 70.0, False),
    (940.0, 3308.0, 70.0, False),
    (-3072.0, 4096.0, 73.0, True),
    (3072.0, 4096.0, 73.0, True),
    (-1792.0, 4184.0, 70.0, False),
    (1792.0, 4184.0, 70.0, False),
    (0.0, 4240.0, 70.0, False),
)

_ENV_RE = re.compile(r"%([^%]+)%|\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


@dataclass(frozen=True)
class CarWireState:
    pos: tuple[float, float, float]
    ypr: tuple[float, float, float]
    vel: tuple[float, float, float]
    ang_vel: tuple[float, float, float]
    boost: float
    air_state: int
    dodge_timeout: float
    demolished_timeout: float
    has_jumped: bool
    has_double_jumped: bool
    has_dodged: bool
    is_supersonic: bool


@dataclass(frozen=True)
class ArenaWireState:
    frame_num: int
    seconds_elapsed: float
    blue_goals: int
    orange_goals: int
    ball_pos: tuple[float, float, float]
    ball_vel: tuple[float, float, float]
    ball_ang: tuple[float, float, float]
    boost_pads: tuple[tuple[bool, float], ...]
    cars: tuple[CarWireState, CarWireState]


def parse_car_fields(tokens: Sequence[str]) -> CarWireState:
    if len(tokens) != 20:
        raise ValueError(f"Expected 20 car fields, got {len(tokens)}")
    vals = [float(x) for x in tokens[:13]]
    air_state = int(tokens[13])
    dodge_to = float(tokens[14])
    demo_to = float(tokens[15])
    return CarWireState(
        pos=(vals[0], vals[1], vals[2]),
        ypr=(vals[3], vals[4], vals[5]),
        vel=(vals[6], vals[7], vals[8]),
        ang_vel=(vals[9], vals[10], vals[11]),
        boost=vals[12],
        air_state=air_state,
        dodge_timeout=dodge_to,
        demolished_timeout=demo_to,
        has_jumped=bool(int(tokens[16])),
        has_double_jumped=bool(int(tokens[17])),
        has_dodged=bool(int(tokens[18])),
        is_supersonic=bool(int(tokens[19])),
    )


def parse_state_line(line: str) -> ArenaWireState:
    sections = line.strip().split("|")
    if len(sections) != 4:
        raise ValueError(f"Malformed STATE line: {line!r}")
    head = sections[0].split()
    if len(head) != 14 or head[0] != "S":
        raise ValueError(f"Malformed STATE header: {sections[0]!r}")

    pad_tokens = sections[1].split()
    if len(pad_tokens) != 68:
        raise ValueError(f"Expected 68 boost pad tokens, got {len(pad_tokens)}")
    pads = tuple(
        (bool(int(pad_tokens[2 * i])), float(pad_tokens[2 * i + 1]))
        for i in range(34)
    )
    return ArenaWireState(
        frame_num=int(head[1]),
        seconds_elapsed=float(head[2]),
        blue_goals=int(head[3]),
        orange_goals=int(head[4]),
        ball_pos=(float(head[5]), float(head[6]), float(head[7])),
        ball_vel=(float(head[8]), float(head[9]), float(head[10])),
        ball_ang=(float(head[11]), float(head[12]), float(head[13])),
        boost_pads=pads,
        cars=(parse_car_fields(sections[2].split()), parse_car_fields(sections[3].split())),
    )


def _frame_packet(payload: bytes) -> bytes:
    return struct.pack("!H", len(payload)) + payload


def _send_framed(sock: socket.socket, payload: bytes) -> None:
    sock.sendall(_frame_packet(payload))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("RLBot v5 bot socket closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_framed(sock: socket.socket) -> bytes:
    (size,) = struct.unpack("!H", _recv_exact(sock, 2))
    return _recv_exact(sock, size)


def build_field_info() -> Any:
    from rlbot_flatbuffers import BoostPad, FieldInfo, GoalInfo, Vector3

    boost_pads = [
        BoostPad(location=Vector3(x, y, z), is_full_boost=is_full)
        for x, y, z, is_full in BOOST_PAD_COORDS
    ]
    goals = [
        GoalInfo(team_num=0, location=Vector3(0.0, -5120.0, 321.3875), direction=Vector3(0.0, 1.0, 0.0), width=1785.5, height=642.775),
        GoalInfo(team_num=1, location=Vector3(0.0, 5120.0, 321.3875), direction=Vector3(0.0, -1.0, 0.0), width=1785.5, height=642.775),
    ]
    return FieldInfo(boost_pads=boost_pads, goals=goals)


_STATIC_FLAT_CACHE: dict[str, Any] = {}


def _flat_static() -> dict[str, Any]:
    if not _STATIC_FLAT_CACHE:
        from rlbot_flatbuffers import (
            BoxShape,
            CorePacket,
            MatchPhase,
            Rotator,
            ScoreInfo,
            SphereShape,
            Vector2,
            Vector3,
        )
        _STATIC_FLAT_CACHE["zero_rot"] = Rotator(0.0, 0.0, 0.0)
        _STATIC_FLAT_CACHE["zero_vec2"] = Vector2(0.0, 0.0)
        _STATIC_FLAT_CACHE["hitbox"] = BoxShape(length=118.007, width=84.199, height=36.159)
        _STATIC_FLAT_CACHE["hitbox_offset"] = Vector3(13.87566, 0.0, 20.75499)
        _STATIC_FLAT_CACHE["empty_score"] = ScoreInfo()
        _STATIC_FLAT_CACHE["ball_shape"] = SphereShape(diameter=182.5)
        _STATIC_FLAT_CACHE["active_phase"] = MatchPhase.Active
        _STATIC_FLAT_CACHE["field_info_frame"] = _frame_packet(CorePacket(message=build_field_info()).pack())
    return _STATIC_FLAT_CACHE


def build_ball_prediction(state: ArenaWireState, num_slices: int = 360) -> Any:
    """Predict 6 seconds of Soccar ball physics at 60 Hz for RLBot v5 bots."""
    from rlbot_flatbuffers import BallPrediction, Physics, PredictionSlice, Vector3

    static = _flat_static()
    zero_rot = static["zero_rot"]
    dt = 1.0 / 60.0
    r = 91.25
    x, y, z = state.ball_pos
    vx, vy, vz = state.ball_vel
    ax, ay, az = state.ball_ang
    ang_vel = Vector3(ax, ay, az)
    t = state.seconds_elapsed + (1.0 / 120.0)
    drag = max(0.0, 1.0 - 0.0305 * dt)
    slices: list[PredictionSlice] = []
    append = slices.append
    for _ in range(num_slices):
        vz -= 650.0 * dt
        vx *= drag
        vy *= drag
        vz *= drag
        x += vx * dt
        y += vy * dt
        z += vz * dt
        t += dt
        if x > 4096.0 - r:
            x = 4096.0 - r
            vx = -abs(vx) * 0.6
        elif x < -4096.0 + r:
            x = -4096.0 + r
            vx = abs(vx) * 0.6
        if y > 5120.0 - r:
            y = 5120.0 - r
            vy = -abs(vy) * 0.6
        elif y < -5120.0 + r:
            y = -5120.0 + r
            vy = abs(vy) * 0.6
        if z < r:
            z = r
            vz = abs(vz) * 0.6
        elif z > 2044.0 - r:
            z = 2044.0 - r
            vz = -abs(vz) * 0.6
        append(
            PredictionSlice(
                game_seconds=t,
                physics=Physics(
                    location=Vector3(x, y, z),
                    rotation=zero_rot,
                    velocity=Vector3(vx, vy, vz),
                    angular_velocity=ang_vel,
                ),
            )
        )
    return BallPrediction(slices=slices)


def wire_to_game_packet(state: ArenaWireState, names: tuple[str, str], opp_last_ctrl: Any) -> Any:
    from rlbot_flatbuffers import (
        AirState,
        BallInfo,
        BoostPadState,
        GamePacket,
        MatchInfo,
        Physics,
        PlayerInfo,
        Rotator,
        TeamInfo,
        Vector3,
    )

    static = _flat_static()
    hitbox = static["hitbox"]
    hitbox_offset = static["hitbox_offset"]
    empty_score = static["empty_score"]
    zero_vec2 = static["zero_vec2"]
    zero_rot = static["zero_rot"]
    ball_shape = static["ball_shape"]
    active_phase = static["active_phase"]

    players: list[PlayerInfo] = []
    for idx, car in enumerate(state.cars):
        players.append(
            PlayerInfo(
                physics=Physics(
                    location=Vector3(*car.pos),
                    rotation=Rotator(pitch=car.ypr[1], yaw=car.ypr[0], roll=car.ypr[2]),
                    velocity=Vector3(*car.vel),
                    angular_velocity=Vector3(*car.ang_vel),
                ),
                score_info=empty_score,
                hitbox=hitbox,
                hitbox_offset=hitbox_offset,
                air_state=AirState(car.air_state),
                dodge_timeout=car.dodge_timeout,
                demolished_timeout=car.demolished_timeout,
                is_supersonic=car.is_supersonic,
                is_bot=True,
                name=names[idx],
                team=idx,
                boost=car.boost,
                player_id=idx + 1,
                accolades=[],
                last_input=opp_last_ctrl,
                has_jumped=car.has_jumped,
                has_double_jumped=car.has_double_jumped,
                has_dodged=car.has_dodged,
                dodge_dir=zero_vec2,
            )
        )

    return GamePacket(
        players=players,
        boost_pads=[BoostPadState(is_active=active, timer=timer) for active, timer in state.boost_pads],
        balls=[
            BallInfo(
                physics=Physics(
                    location=Vector3(*state.ball_pos),
                    rotation=zero_rot,
                    velocity=Vector3(*state.ball_vel),
                    angular_velocity=Vector3(*state.ball_ang),
                ),
                shape=ball_shape,
                charge_level=-1,
                target_speed=0.0,
            )
        ],
        match_info=MatchInfo(
            seconds_elapsed=state.seconds_elapsed + (1.0 / 120.0),
            game_time_remaining=max(0.0, 300.0 - state.seconds_elapsed),
            is_overtime=False,
            is_unlimited_time=False,
            match_phase=active_phase,
            world_gravity_z=-650.0,
            game_speed=1.0,
            last_spectated=0,
            frame_num=state.frame_num + 1,
        ),
        teams=[
            TeamInfo(team_index=0, score=state.blue_goals),
            TeamInfo(team_index=1, score=state.orange_goals),
        ],
        tiles=[],
    )


def _expand_env_vars(raw: str, base_env: dict[str, str]) -> str:
    return _ENV_RE.sub(
        lambda m: base_env.get(m.group(1) or m.group(2) or m.group(3), m.group(0)),
        raw,
    )


def _rewrite_launch_command(
    raw_cmd: str,
    root_dir: Path,
    platform_name: str | None = None,
) -> tuple[str, str | None]:
    """
    Normalize a BotPack `run_command` / `run_command_linux` for the active OS.
    Returns `(command_str, skip_reason_or_none)`.
    """
    plat = platform_name or os.name
    cmd = raw_cmd.strip()

    if not cmd:
        for script_name in ("bot.py", "beastbot.py"):
            if (root_dir / script_name).is_file():
                exe = subprocess.list2cmdline([sys.executable, script_name]) if plat == "nt" else f"{shlex.quote(sys.executable)} {script_name}"
                return exe, None
        return "", "no run_command and no bot.py entry script"

    norm = cmd.replace("\\", "/")
    tokens = shlex.split(norm, posix=True)
    if not tokens:
        return "", "empty run_command"

    def _join_cmd(parts: list[str]) -> str:
        return subprocess.list2cmdline(parts) if plat == "nt" else shlex.join(parts)

    head = tokens[0]
    head_base = Path(head).name.lower()

    # Relative venv wrappers (`../venv/bin/python`, `..\venv\Scripts\python`) rarely
    # exist in a freshly staged botpack; fall back to active interpreter.
    if head_base in ("python", "python3", "python.exe", "python3.exe"):
        resolved_py = (root_dir / head) if ("/" in head or "\\" in head) else None
        has_local_py = bool(
            resolved_py is not None
            and (resolved_py.is_file() or (plat == "nt" and resolved_py.with_suffix(".exe").is_file()))
        )
        if not has_local_py:
            return _join_cmd([sys.executable, *tokens[1:]]), None
        return cmd, None

    if head_base == "uv":
        if shutil.which("uv"):
            return cmd, None
        # Fallback: extract `python ...` after `uv run` if present, or run the `.py` directly.
        if "python" in tokens:
            py_idx = tokens.index("python")
            return _join_cmd([sys.executable, *tokens[py_idx + 1:]]), None
        for idx, tok in enumerate(tokens):
            if tok.endswith(".py"):
                return _join_cmd([sys.executable, *tokens[idx:]]), None
        return "", "uv is not installed and no Python script fallback found"

    if head_base == "dotnet":
        if shutil.which("dotnet"):
            return cmd, None
        return "", "dotnet SDK/runtime is not installed"

    if plat == "nt":
        if head_base == "cmd" and len(tokens) >= 3 and tokens[1].lower() == "/c":
            bat_target = root_dir / tokens[2]
            if not bat_target.exists():
                return "", f"missing Windows launcher script: {bat_target.name}"
            bat_text = bat_target.read_text(encoding="utf-8", errors="replace")
            if "GGLBot.exe" in bat_text and not (root_dir / "GGLBot.exe").is_file():
                return "", "missing Windows binary 'GGLBot.exe' (needs build)"
        return cmd, None

    if head_base == "bash":
        if len(tokens) >= 3 and tokens[1] in ("-lc", "-c") and tokens[2].startswith("./"):
            target = root_dir / tokens[2][2:]
            if not target.exists():
                return "", f"missing Linux launcher script: {target.name}"
            sh_text = target.read_text(encoding="utf-8", errors="replace")
            if "GGLBot" in sh_text and not (root_dir / "GGLBot").is_file():
                return "", "missing Linux binary 'GGLBot' (needs build)"
        return cmd, None

    if head.lower().endswith(".exe"):
        # Check if it's a .NET assembly with a side-by-side `.dll` runnable via `dotnet`.
        dll_candidate = root_dir / Path(head).with_suffix(".dll")
        if dll_candidate.is_file() and shutil.which("dotnet"):
            return shlex.join(["dotnet", str(dll_candidate), *tokens[1:]]), None
        return "", f"Windows executable '{head}' has no Linux binary or dotnet host"

    exe_candidate = root_dir / head
    if head.startswith("./") or "/" in head:
        if not exe_candidate.is_file():
            return "", f"missing Linux binary '{head}' (needs build)"
        return cmd, None

    if not shutil.which(head) and not exe_candidate.is_file():
        return "", f"missing executable '{head}'"
    return cmd, None


def is_opponent_launchable(bot_toml_path: Path, platform_name: str | None = None) -> tuple[bool, str]:
    """Check whether an opponent's bot.toml can actually be launched on the current host."""
    try:
        data = tomllib.loads(bot_toml_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"unreadable bot.toml: {exc}"
    settings = data.get("settings", {})
    root_dir = (bot_toml_path.parent / str(settings.get("root_dir", "."))).resolve()
    plat = platform_name or os.name
    raw_cmd = (
        str(settings.get("run_command", ""))
        if plat == "nt"
        else (str(settings.get("run_command_linux", "")) or str(settings.get("run_command", "")))
    )
    _, skip_reason = _rewrite_launch_command(raw_cmd, root_dir, platform_name=plat)
    return (skip_reason is None, skip_reason or "")


def _resolve_bot_launch(bot_toml_path: Path, port: int) -> tuple[str, Path, dict[str, str], str, str]:
    data = tomllib.loads(bot_toml_path.read_text(encoding="utf-8"))
    settings = data["settings"]
    root_dir = (bot_toml_path.parent / str(settings.get("root_dir", "."))).resolve()
    name = str(settings.get("name", bot_toml_path.stem))
    agent_id = str(settings.get("agent_id", ""))
    raw_cmd = (
        str(settings.get("run_command", ""))
        if os.name == "nt"
        else (str(settings.get("run_command_linux", "")) or str(settings.get("run_command", "")))
    )
    run_cmd, skip_reason = _rewrite_launch_command(raw_cmd, root_dir)
    if skip_reason is not None or not run_cmd:
        raise RuntimeError(f"Unlaunchable bot '{name}' ({bot_toml_path}): {skip_reason or 'no command'}")

    env = os.environ.copy()
    env_table = settings.get("environment", {})
    for k, v in env_table.items():
        if k not in ("windows", "linux") and isinstance(v, str):
            env[k] = _expand_env_vars(v, env)
    plat_key = "windows" if os.name == "nt" else "linux"
    if isinstance(env_table.get(plat_key), dict):
        for k, v in env_table[plat_key].items():
            if isinstance(v, str):
                env[k] = _expand_env_vars(v, env)

    env["RLBOT_AGENT_ID"] = agent_id
    env["RLBOT_SERVER_IP"] = "127.0.0.1"
    env["RLBOT_SERVER_PORT"] = str(port)
    return run_cmd, root_dir, env, name, agent_id


class ArenaHostClient:
    """Persistent wrapper around `Carnage --arena-host` over stdin/stdout."""

    def __init__(self, arena_bin: Path, meshes_path: Path, policy_dir: Path) -> None:
        self.arena_bin = Path(arena_bin)
        self.meshes_path = Path(meshes_path)
        self.policy_dir = Path(policy_dir)
        self.proc = subprocess.Popen(
            [str(self.arena_bin), "--arena-host", str(self.meshes_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        startup_lines: list[str] = []
        while True:
            raw = self.proc.stdout.readline()
            if not raw:
                raise RuntimeError(f"ArenaHost exited before READY. Output:\n" + "\n".join(startup_lines[-15:]))
            line = raw.strip()
            startup_lines.append(line)
            if line == "READY":
                break
            if line.startswith("ERR "):
                raise RuntimeError(f"ArenaHost startup error: {line}")

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()

    def play_match_with_rlbot_v5(
        self,
        opp_bot_toml: Path,
        carnage_team: int,
        match_seconds: float,
        tick_skip: int = 8,
        action_delay: int = 7,
        connect_timeout: float = 20.0,
    ) -> tuple[int, int]:
        from rlbot_flatbuffers import (
            ControllerState,
            ControllableInfo,
            ControllableTeamInfo,
            CorePacket,
            CustomBot,
            DisconnectSignal,
            GameMode,
            InitComplete,
            InterfacePacket,
            Launcher,
            MatchConfiguration,
            PlayerConfiguration,
            PlayerInput,
        )
        from rlbot.config import load_player_config

        assert self.proc.stdin is not None and self.proc.stdout is not None
        opp_team = 1 - carnage_team

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        port = int(srv.getsockname()[1])
        srv.listen(1)
        srv.settimeout(connect_timeout)

        run_cmd, cwd, env, opp_name, opp_agent_id = _resolve_bot_launch(opp_bot_toml, port)
        opp_proc = subprocess.Popen(run_cmd, cwd=str(cwd), env=env, shell=True)
        conn: socket.socket | None = None
        opp_ctrl = ControllerState()
        last_sent_ctrl = ControllerState()

        try:
            deadline = time.monotonic() + connect_timeout
            srv.settimeout(min(0.5, connect_timeout))
            while True:
                try:
                    conn, _ = srv.accept()
                    break
                except socket.timeout:
                    rc = opp_proc.poll()
                    if rc is not None:
                        raise RuntimeError(f"Opponent '{opp_name}' exited before connecting (code {rc})")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError(f"Timed out waiting for opponent '{opp_name}' to connect")
                    srv.settimeout(min(0.5, remaining))
            conn.settimeout(connect_timeout)
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

            # Read initial ConnectionSettings packet from opponent.
            conn_pkt = InterfacePacket.unpack(_recv_framed(conn))
            conn_msg = getattr(conn_pkt, "message", conn_pkt)
            wants_ball_predictions = bool(getattr(conn_msg, "wants_ball_predictions", False))

            opp_cfg = load_player_config(opp_bot_toml, opp_team, loadout_override="", auto_start=False)
            opp_cfg.player_id = opp_team + 1
            carnage_cfg = PlayerConfiguration(
                variety=CustomBot(name="Carnage-Lite", root_dir=".", run_command="", agent_id="carnage/carnage-lite", hivemind=False),
                team=carnage_team,
                player_id=carnage_team + 1,
            )
            players_cfg = [carnage_cfg, opp_cfg] if carnage_team == 0 else [opp_cfg, carnage_cfg]
            match_cfg = MatchConfiguration(
                launcher=Launcher.NoLaunch,
                launcher_arg="",
                auto_start_agents=False,
                wait_for_agents=True,
                game_map_upk="Stadium_P",
                player_configurations=players_cfg,
                script_configurations=[],
                game_mode=getattr(GameMode, "Soccar", getattr(GameMode, "Soccer", None)),
            )

            _send_framed(conn, CorePacket(message=match_cfg).pack())
            conn.sendall(_flat_static()["field_info_frame"])
            _send_framed(
                conn,
                CorePacket(
                    message=ControllableTeamInfo(
                        team=opp_team,
                        controllables=[ControllableInfo(index=opp_team, identifier=opp_team + 1)],
                    )
                ).pack(),
            )

            # Wait for InitComplete from opponent.
            while True:
                pkt = InterfacePacket.unpack(_recv_framed(conn))
                msg = getattr(pkt, "message", pkt)
                if isinstance(msg, InitComplete) or getattr(msg, "type", None) == "InitComplete":
                    break

            self.proc.stdin.write(
                f"START {1 if carnage_team == 0 else 0} {match_seconds} {tick_skip} {action_delay} {self.policy_dir}\n"
            )
            self.proc.stdin.flush()

            names = ("Carnage-Lite", opp_name) if carnage_team == 0 else (opp_name, "Carnage-Lite")
            sent_initial_prediction = False
            last_pred_frame = -100
            last_pred_vel: tuple[float, float, float] | None = None

            while True:
                raw = self.proc.stdout.readline()
                if not raw:
                    raise EOFError("ArenaHost ended unexpectedly")
                line = raw.strip()
                if line.startswith("DONE "):
                    parts = line.split()
                    blue_goals, orange_goals = int(parts[1]), int(parts[2])
                    try:
                        _send_framed(conn, CorePacket(message=DisconnectSignal()).pack())
                    except Exception:
                        pass
                    return (blue_goals, orange_goals) if carnage_team == 0 else (orange_goals, blue_goals)
                if line.startswith("ERR "):
                    raise RuntimeError(f"ArenaHost error: {line}")
                if not line.startswith("S "):
                    continue

                wire = parse_state_line(line)
                outbound_chunks: list[bytes] = []
                if wants_ball_predictions:
                    vx, vy, vz = wire.ball_vel
                    vel_jump = (
                        last_pred_vel is None
                        or (abs(vx - last_pred_vel[0]) + abs(vy - last_pred_vel[1]) + abs(vz - last_pred_vel[2])) > 20.0
                    )
                    if not sent_initial_prediction or vel_jump or (wire.frame_num - last_pred_frame) >= 12:
                        outbound_chunks.append(_frame_packet(CorePacket(message=build_ball_prediction(wire)).pack()))
                        last_pred_frame = wire.frame_num
                        last_pred_vel = wire.ball_vel
                        if not sent_initial_prediction:
                            conn.sendall(b"".join(outbound_chunks))
                            outbound_chunks.clear()
                            time.sleep(0.02)
                            sent_initial_prediction = True
                game_pkt = wire_to_game_packet(wire, names, last_sent_ctrl)
                outbound_chunks.append(_frame_packet(CorePacket(message=game_pkt).pack()))
                conn.sendall(b"".join(outbound_chunks))

                # Drain opponent response until PlayerInput arrives for this tick.
                while True:
                    ipkt = InterfacePacket.unpack(_recv_framed(conn))
                    imsg = getattr(ipkt, "message", ipkt)
                    if isinstance(imsg, PlayerInput):
                        opp_ctrl = imsg.controller_state
                        last_sent_ctrl = opp_ctrl
                        break
                    if getattr(imsg, "type", None) == "PlayerInput":
                        opp_ctrl = imsg.value.controller_state
                        last_sent_ctrl = opp_ctrl
                        break

                self.proc.stdin.write(
                    f"C {opp_ctrl.throttle} {opp_ctrl.steer} {opp_ctrl.pitch} {opp_ctrl.yaw} {opp_ctrl.roll} "
                    f"{int(bool(opp_ctrl.jump))} {int(bool(opp_ctrl.boost))} {int(bool(opp_ctrl.handbrake))}\n"
                )
                self.proc.stdin.flush()
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            srv.close()
            if opp_proc.poll() is None:
                opp_proc.terminate()
                try:
                    opp_proc.wait(timeout=3)
                except Exception:
                    opp_proc.kill()
