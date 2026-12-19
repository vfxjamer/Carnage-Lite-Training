#pragma once

#include <GigaLearnCPP/SkillTrackerConfig.h>
#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace Carnage::Eval {
	struct TieredSkillConfig {
		bool enabled = false;
		std::filesystem::path executablePath;
		std::filesystem::path meshesPath = "collision_meshes";
		std::filesystem::path botpackDir;
		std::filesystem::path scriptPath;
		std::string pythonExe;
		int gamesPerBot = 50;
		float matchSeconds = 300.f;
		float advanceWinRate = 0.50f;
		bool includeNon1v1Tagged = true;
		bool writeCsv = false;
	};

	namespace detail {
		inline float TierNameToIndex(const std::string& tier) {
			if (tier == "silver") return 1.f;
			if (tier == "gold") return 2.f;
			if (tier == "platinum") return 3.f;
			if (tier == "diamond") return 4.f;
			if (tier == "grand_champ") return 5.f;
			if (tier == "ssl") return 6.f;
			return 0.f;
		}
		inline std::string QuoteShellArg(const std::string& value) {
#ifdef _WIN32
			std::string out = "\"";
			for (char ch : value) {
				if (ch == '"')
					out += "\\\"";
				else
					out += ch;
			}
			out += '"';
			return out;
#else
			std::string out = "'";
			for (char ch : value) {
				if (ch == '\'')
					out += "'\\''";
				else
					out += ch;
			}
			out += '\'';
			return out;
#endif
		}

		inline std::filesystem::path ResolveExecutablePath(const std::filesystem::path& argv0) {
#ifdef _WIN32
			char buf[MAX_PATH] = {};
			DWORD len = GetModuleFileNameA(NULL, buf, MAX_PATH);
			if (len > 0 && len < MAX_PATH) {
				std::error_code ec;
				auto canonical = std::filesystem::weakly_canonical(std::filesystem::path(buf), ec);
				if (!ec && std::filesystem::exists(canonical, ec))
					return canonical;
				return std::filesystem::path(buf);
			}
#endif
			if (!argv0.empty()) {
				std::error_code ec;
				auto canonical = std::filesystem::weakly_canonical(argv0, ec);
				if (!ec && std::filesystem::exists(canonical, ec))
					return canonical;
			}
			return argv0;
		}

		inline void AppendParentCandidates(
			std::vector<std::filesystem::path>& out,
			const std::filesystem::path& baseDir,
			const std::filesystem::path& rel,
			int maxLevels = 4
		) {
			if (baseDir.empty())
				return;
			std::filesystem::path cur = baseDir;
			for (int i = 0; i <= maxLevels; ++i) {
				out.push_back(cur / rel);
				if (!cur.has_parent_path() || cur.parent_path() == cur)
					break;
				cur = cur.parent_path();
			}
		}

		inline std::filesystem::path ResolveTieredScriptPath(const std::filesystem::path& configured, const std::filesystem::path& exePath) {
			std::error_code ec;
			if (!configured.empty() && std::filesystem::exists(configured, ec))
				return std::filesystem::weakly_canonical(configured, ec);
			std::vector<std::filesystem::path> candidates = {
				"rlbot_v5/tiered_eval.py",
				"../rlbot_v5/tiered_eval.py",
				"../../rlbot_v5/tiered_eval.py",
				"../../../rlbot_v5/tiered_eval.py",
			};
			const auto resolvedExe = ResolveExecutablePath(exePath);
			if (!resolvedExe.empty())
				AppendParentCandidates(candidates, resolvedExe.parent_path(), "rlbot_v5/tiered_eval.py", 4);
			for (const auto& candidate : candidates) {
				if (std::filesystem::exists(candidate, ec))
					return std::filesystem::weakly_canonical(candidate, ec);
			}
			return configured;
		}

		inline std::filesystem::path ResolveBotpackDir(const std::filesystem::path& configured, const std::filesystem::path& exePath) {
			std::error_code ec;
			if (!configured.empty() && std::filesystem::exists(configured, ec))
				return std::filesystem::weakly_canonical(configured, ec);
			std::vector<std::filesystem::path> candidates = {
				"botpack",
				"rlbot_v5/botpack",
				"../botpack",
				"../../botpack",
				"../../../botpack",
			};
			const auto resolvedExe = ResolveExecutablePath(exePath);
			if (!resolvedExe.empty()) {
				AppendParentCandidates(candidates, resolvedExe.parent_path(), "botpack", 4);
				AppendParentCandidates(candidates, resolvedExe.parent_path(), "rlbot_v5/botpack", 4);
			}
#ifdef _WIN32
			if (const char* localAppData = std::getenv("LOCALAPPDATA")) {
				const std::filesystem::path base(localAppData);
				candidates.push_back(base / "RLBot5" / "bots" / "bob_build_x86_64-windows");
				candidates.push_back(base / "RLBotGUIX" / "RLBotPackDeletable" / "RLBotPack-master" / "RLBotPack");
			}
#else
			candidates.push_back("/tmp/botpack");
			candidates.push_back("/kaggle/working/botpack");
#endif
			for (const auto& candidate : candidates) {
				if (std::filesystem::exists(candidate, ec))
					return std::filesystem::weakly_canonical(candidate, ec);
			}
			return configured;
		}

		inline std::string ResolvePythonExe(const std::string& configured, const std::filesystem::path& exePath) {
			if (!configured.empty())
				return configured;
#ifdef _WIN32
			std::error_code ec;
			if (const char* envPy = std::getenv("CARNAGE_PYTHON_EXE")) {
				if (std::filesystem::exists(envPy, ec))
					return std::string(envPy);
			}
			std::vector<std::filesystem::path> venvCandidates = {
				".venv/Scripts/python.exe",
				"venv/Scripts/python.exe",
			};
			const auto resolvedExe = ResolveExecutablePath(exePath);
			if (!resolvedExe.empty()) {
				AppendParentCandidates(venvCandidates, resolvedExe.parent_path(), ".venv/Scripts/python.exe", 4);
				AppendParentCandidates(venvCandidates, resolvedExe.parent_path(), "venv/Scripts/python.exe", 4);
			}
			if (const char* localAppData = std::getenv("LOCALAPPDATA")) {
				const std::filesystem::path botsDir = std::filesystem::path(localAppData) / "RLBot5" / "bots";
				venvCandidates.push_back(botsDir / "Carnage new" / "venv" / "Scripts" / "python.exe");
				venvCandidates.push_back(botsDir / "Carnage v1" / "venv" / "Scripts" / "python.exe");
				venvCandidates.push_back(botsDir / "carnage" / "venv" / "Scripts" / "python.exe");
			}
			for (const auto& pyPath : venvCandidates) {
				const auto siteFlat = pyPath.parent_path().parent_path() / "Lib" / "site-packages" / "rlbot_flatbuffers";
				if (std::filesystem::exists(pyPath, ec) && std::filesystem::exists(siteFlat, ec))
					return std::filesystem::weakly_canonical(pyPath, ec).string();
			}
			return "py";
#else
			return "python3";
#endif
		}
	}

	inline GGL::ExternalSkillEvalResult RunTieredExternalEval(
		const TieredSkillConfig& cfg,
		const GGL::ExternalSkillEvalRequest& req
	) {
		GGL::ExternalSkillEvalResult result;
		const auto arenaBin = detail::ResolveExecutablePath(cfg.executablePath);
		const auto scriptPath = detail::ResolveTieredScriptPath(cfg.scriptPath, arenaBin);
		if (scriptPath.empty() || !std::filesystem::exists(scriptPath)) {
			RG_LOG("[TieredELO] Script not found: " << scriptPath.string());
			return result;
		}
		const auto botpackDir = detail::ResolveBotpackDir(cfg.botpackDir, arenaBin);
		if (botpackDir.empty() || !std::filesystem::exists(botpackDir)) {
			RG_LOG("[TieredELO] --botpack-dir missing or not found: " << botpackDir.string());
			return result;
		}
		std::error_code meshEc;
		const auto resolvedMeshes = std::filesystem::exists(cfg.meshesPath, meshEc)
			? std::filesystem::weakly_canonical(cfg.meshesPath, meshEc)
			: cfg.meshesPath;

		const std::string pythonExe = detail::ResolvePythonExe(cfg.pythonExe, arenaBin);

		const std::filesystem::path outJson = req.currentPolicyFolder / "tiered_eval_result.json";
		std::ostringstream cmd;
		cmd << detail::QuoteShellArg(pythonExe) << ' '
			<< detail::QuoteShellArg(scriptPath.string())
			<< " --arena-bin " << detail::QuoteShellArg(arenaBin.string())
			<< " --meshes " << detail::QuoteShellArg(resolvedMeshes.string())
			<< " --policy " << detail::QuoteShellArg(req.currentPolicyFolder.string())
			<< " --botpack-dir " << detail::QuoteShellArg(botpackDir.string())
			<< " --out-json " << detail::QuoteShellArg(outJson.string())
			<< " --games-per-opponent " << cfg.gamesPerBot
			<< " --match-seconds " << cfg.matchSeconds
			<< " --advance-win-rate " << cfg.advanceWinRate
			<< " --timesteps " << req.totalTimesteps;
		if (cfg.writeCsv && !req.saveFolder.empty())
			cmd << " --results-dir " << detail::QuoteShellArg((req.saveFolder / "tiered_elo").string());
		if (!cfg.writeCsv)
			cmd << " --no-csv";
		if (cfg.includeNon1v1Tagged)
			cmd << " --include-non-1v1-tagged";

#ifdef _WIN32
		// Wrap the whole command in outer quotes for cmd.exe /c when multiple arguments are quoted.
		const std::string shellCmd = "\"" + cmd.str() + "\"";
#else
		const std::string shellCmd = cmd.str();
#endif
		const int exitCode = std::system(shellCmd.c_str());
		if (exitCode != 0 || !std::filesystem::exists(outJson)) {
			RG_LOG("[TieredELO] Evaluation process exited with code " << exitCode);
			return result;
		}

		std::ifstream in(outJson);
		if (!in.good())
			return result;

		nlohmann::json j = nlohmann::json::parse(in);
		result.handled = j.value("handled", false);
		result.newRating = j.value("new_rating", req.currentRating);
		result.rankName = j.value("rank", std::string{});
		result.highestTierCleared = j.value("highest_tier_cleared", std::string("none"));
		result.frontierTier = j.value("frontier_tier", std::string("silver"));
		result.summaryLine = j.value("summary", std::string{});
		const float highestIdx = j.value("highest_tier_index", detail::TierNameToIndex(result.highestTierCleared));
		const float frontierIdx = j.value("frontier_tier_index", detail::TierNameToIndex(result.frontierTier));
		result.extraMetrics.emplace_back("Rating/1v1_HighestTier", highestIdx);
		result.extraMetrics.emplace_back("Rating/1v1_FrontierTier", frontierIdx);
		if (j.contains("tier_outcomes") && j["tier_outcomes"].is_array()) {
			for (const auto& row : j["tier_outcomes"]) {
				if (!row.is_object())
					continue;
				const std::string tier = row.value("tier", std::string{});
				if (tier.empty())
					continue;
				result.extraMetrics.emplace_back("Rating/Tier_" + tier + "_WinRate", row.value("win_rate", 0.f));
				result.extraMetrics.emplace_back("Rating/Tier_" + tier + "_Passed", row.value("passed", false) ? 1.f : 0.f);
			}
		}
		return result;
	}
}
