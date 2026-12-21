import sys
import json
import traceback

import socket
import struct

# =======================
# Example implementation of render receiver, using RocketSimVis
# =======================

# Send to RocketSimVis
UDP_IP = "127.0.0.1"
UDP_PORT = 9273
CONTROL_PORT = 9274

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)  # UDP

_ctrl_sock = None
_paused = False
_pending_steps = 0
_speed_scale = 1.0


def _ensure_control_socket():
    global _ctrl_sock
    if _ctrl_sock is not None:
        return
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((UDP_IP, CONTROL_PORT))
        s.setblocking(False)
        _ctrl_sock = s
    except OSError:
        _ctrl_sock = None


def poll_control():
    global _paused, _pending_steps, _speed_scale
    _ensure_control_socket()
    if _ctrl_sock is not None:
        while True:
            try:
                data, _ = _ctrl_sock.recvfrom(4096)
            except (BlockingIOError, OSError):
                break
            try:
                msg = json.loads(data.decode("utf-8"))
            except Exception:
                continue
            cmd = msg.get("cmd")
            if cmd == "pause":
                _paused = True
                _pending_steps = 0
            elif cmd == "play":
                _paused = False
                _pending_steps = 0
            elif cmd == "toggle_pause":
                _paused = not _paused
                _pending_steps = 0
            elif cmd == "step":
                _paused = True
                _pending_steps += max(1, int(msg.get("count", 1)))
            elif cmd == "speed":
                try:
                    _speed_scale = max(0.05, min(8.0, float(msg.get("value", 1.0))))
                except (TypeError, ValueError):
                    pass

    should_wait = False
    if _paused:
        if _pending_steps > 0:
            _pending_steps -= 1
        else:
            should_wait = True
    return should_wait, _speed_scale


def close_control():
    global _ctrl_sock, _paused, _pending_steps, _speed_scale
    if _ctrl_sock is not None:
        try:
            _ctrl_sock.close()
        except OSError:
            pass
        _ctrl_sock = None
    _paused = False
    _pending_steps = 0
    _speed_scale = 1.0


def send_data_to_rsvis(j, gamemode="soccar"):
    json_out = {}
    json_out["gamemode"] = gamemode
    json_out["ball_phys"] = j['ball']
    json_out["ball_phys"].pop('forward', None)
    json_out["ball_phys"].pop('right', None)
    json_out["ball_phys"].pop('up', None)
    json_out["cars"] = []
    for player in j['players']:
        json_out["cars"].append(player)
    json_out["boost_pad_states"] = j['boost_pads']
    if 'goal_scored' in j:
        json_out["goal_scored"] = j['goal_scored']
    if 'scoring_team' in j:
        json_out["scoring_team"] = j['scoring_team']

    sock.sendto(json.dumps(json_out).encode(), (UDP_IP, UDP_PORT))


def render_state(state_json_str):
    try:
        j = json.loads(state_json_str)
        if 'state' in j:
            send_data_to_rsvis(j['state'], j.get('gamemode', 'soccar'))
        else:
            send_data_to_rsvis(j, j.get('gamemode', 'soccar'))
    except Exception:
        print("Exception while sending data:")
        traceback.print_exc()
