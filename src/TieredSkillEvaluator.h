#pragma once

#include <GigaLearnCPP/SkillTrackerConfig.h>
#include <nlohmann/json.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace Carnage::Eval {
	struct TieredSkillConfig {
		bool enabled = true;
		std::filesystem::path executablePath;
		std::filesystem::path meshesPath = "collision_meshes";
		std::filesystem::path botpackDir;
		std::filesystem::path scriptPath;
		std::string pythonExe;
		int gamesPerBot = 2;
		float matchSeconds = 120.f;
		float advanceWinRate = 0.50f;
		bool includeNon1v1Tagged = true;
	};

	namespace detail {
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

		inline std::filesystem::path ResolveTieredScriptPath(const std::filesystem::path& configured, const std::filesystem::path& exePath) {
			if (!configured.empty() && std::filesystem::exists(configured))
				return configured;
			std::vector<std::filesystem::path> candidates = {
				"rlbot_v5/tiered_eval.py",
				"../rlbot_v5/tiered_eval.py",
				"../../rlbot_v5/tiered_eval.py",
			};
			if (!exePath.empty()) {
				const auto exeDir = exePath.parent_path();
				candidates.push_back(exeDir / "rlbot_v5/tiered_eval.py");
				candidates.push_back(exeDir.parent_path() / "rlbot_v5/tiered_eval.py");
				candidates.push_back(exeDir.parent_path().parent_path() / "rlbot_v5/tiered_eval.py");
			}
			for (const auto& candidate : candidates) {
				if (std::filesystem::exists(candidate))
					return std::filesystem::weakly_canonical(candidate);
			}
			return configured;
		}

		inline std::filesystem::path ResolveBotpackDir(const std::filesystem::path& configured, const std::filesystem::path& exePath) {
			if (!configured.empty() && std::filesystem::exists(configured))
				return configured;
			std::vector<std::filesystem::path> candidates = {
				"botpack",
				"rlbot_v5/botpack",
				"../botpack",
				"../../botpack",
				"/tmp/botpack",
				"/kaggle/working/botpack",
			};
			if (!exePath.empty()) {
				const auto exeDir = exePath.parent_path();
				candidates.push_back(exeDir / "botpack");
				candidates.push_back(exeDir.parent_path() / "botpack");
				candidates.push_back(exeDir.parent_path() / "rlbot_v5/botpack");
			}
			for (const auto& candidate : candidates) {
				if (std::filesystem::exists(candidate))
					return std::filesystem::weakly_canonical(candidate);
			}
			return configured;
		}
	}

	inline GGL::ExternalSkillEvalResult RunTieredExternalEval(
		const TieredSkillConfig& cfg,
		const GGL::ExternalSkillEvalRequest& req
	) {
		GGL::ExternalSkillEvalResult result;
		const auto scriptPath = detail::ResolveTieredScriptPath(cfg.scriptPath, cfg.executablePath);
		if (scriptPath.empty() || !std::filesystem::exists(scriptPath)) {
			RG_LOG("[TieredELO] Script not found: " << scriptPath.string());
			return result;
		}
		const auto botpackDir = detail::ResolveBotpackDir(cfg.botpackDir, cfg.executablePath);
		if (botpackDir.empty() || !std::filesystem::exists(botpackDir)) {
			RG_LOG("[TieredELO] --botpack-dir missing or not found: " << botpackDir.string());
			return result;
		}

		const std::string pythonExe = !cfg.pythonExe.empty()
			? cfg.pythonExe
			:
#ifdef _WIN32
			"py";
#else
			"python3";
#endif

		const std::filesystem::path outJson = req.currentPolicyFolder / "tiered_eval_result.json";
		std::ostringstream cmd;
		cmd << detail::QuoteShellArg(pythonExe) << ' '
			<< detail::QuoteShellArg(scriptPath.string())
			<< " --arena-bin " << detail::QuoteShellArg(cfg.executablePath.string())
			<< " --meshes " << detail::QuoteShellArg(cfg.meshesPath.string())
			<< " --policy " << detail::QuoteShellArg(req.currentPolicyFolder.string())
			<< " --botpack-dir " << detail::QuoteShellArg(botpackDir.string())
			<< " --out-json " << detail::QuoteShellArg(outJson.string())
			<< " --games-per-opponent " << cfg.gamesPerBot
			<< " --match-seconds " << cfg.matchSeconds
			<< " --advance-win-rate " << cfg.advanceWinRate
			<< " --timesteps " << req.totalTimesteps;
		if (!req.saveFolder.empty())
			cmd << " --results-dir " << detail::QuoteShellArg((req.saveFolder / "tiered_elo").string());
		if (cfg.includeNon1v1Tagged)
			cmd << " --include-non-1v1-tagged";

		const int exitCode = std::system(cmd.str().c_str());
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
		return result;
	}
}
