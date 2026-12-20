#pragma once
#include "../FrameworkTorch.h"
#include <GigaLearnCPP/Util/Utils.h>
#include <nlohmann/json.hpp>

namespace GGL {
	struct WelfordStat {
		double runningMean = 0, runningVariance = 0;

		int64_t count = 0;
		int64_t maxCount = 10'000;

		WelfordStat() {};

		void Increment(const FList& samples) {
			Increment(samples.data(), (int64_t)samples.size());
		}

		void Increment(const float* samples, int64_t numSamples) {
			for (int64_t i = 0; i < numSamples; i++) {
				const double val = (double)samples[i];
				if (!std::isfinite(val))
					continue;
				double delta = val - runningMean;
				double deltaN = delta / (double)(count + 1);

				runningMean += deltaN;
				runningVariance += delta * deltaN * (double)count;
				count++;
				if (maxCount > 1 && count > maxCount) {
					runningVariance *= (double)(maxCount - 1) / (double)(count - 1);
					count = maxCount;
				}
			}
		}

		// Exact Chan parallel Welford merge of an entire batch summary (count, mean, M2 = sum((x - mean)^2)).
		void IncrementBatchStats(int64_t batchCount, double batchMean, double batchM2) {
			if (batchCount <= 0 || !std::isfinite(batchMean) || !std::isfinite(batchM2) || batchM2 < 0.0)
				return;
			if (count == 0) {
				runningMean = batchMean;
				runningVariance = batchM2;
				count = batchCount;
			} else {
				const double cA = (double)count;
				const double cB = (double)batchCount;
				const double cTot = cA + cB;
				const double delta = batchMean - runningMean;
				runningMean += delta * (cB / cTot);
				runningVariance += batchM2 + delta * delta * (cA * cB / cTot);
				count += batchCount;
			}
			if (maxCount > 1 && count > maxCount) {
				runningVariance *= (double)(maxCount - 1) / (double)(count - 1);
				count = maxCount;
			}
		}

		void Reset() {
			*this = WelfordStat();
		}

		double GetMean() const {
			if (count < 2)
				return 0;

			return runningMean;
		}

		double GetSTD(double minStd = 1e-6) const {
			if (count < 2)
				return 1;

			double curVar = runningVariance / (count - 1);
			if (curVar <= 0.0 || !std::isfinite(curVar))
				curVar = 1.0;
			return std::max(minStd, sqrt(curVar));
		}

		nlohmann::json ToJSON() const {
			nlohmann::json result = {};
			result["mean"] = runningMean;
			result["var"] = runningVariance;
			result["count"] = count;
			return result;
		}

		void ReadFromJSON(const nlohmann::json& json) {
			double m = json.value("mean", 0.0);
			double v = json.value("var", 0.0);
			int64_t c = json.value("count", int64_t{ 0 });
			if (!std::isfinite(m) || !std::isfinite(v) || v < 0.0 || c < 0) {
				Reset();
				return;
			}
			runningMean = m;
			runningVariance = v;
			count = c;
		}
	};

	struct BatchedWelfordStat {
		int width;
		std::vector<double> runningMeans, runningVariances;

		int64_t count = 0;

		BatchedWelfordStat(int width) : width(width) {
			runningMeans.resize(width);
			runningVariances.resize(width);
		};

		void IncrementRow(const float* samples) {
			const double c = (double)count;
			const double invCount1 = 1.0 / (c + 1.0);
			const double weight = c * invCount1;
			double* const mPtr = runningMeans.data();
			double* const vPtr = runningVariances.data();
			for (int i = 0; i < width; i++) {
				double delta = (double)samples[i] - mPtr[i];
				mPtr[i] += delta * invCount1;
				vPtr[i] += delta * delta * weight;
			}
			count++;
		}

		void Reset() {
			*this = BatchedWelfordStat(width);
		}

		const std::vector<double>& GetMean() {
			return runningMeans;
		}

		std::vector<double> GetSTD() {
			std::vector<double> result(width);
			GetSTDInto(result);
			return result;
		}

		void GetSTDInto(std::vector<double>& result) const {
			result.resize(width);
			if (count < 2) {
				std::fill(result.begin(), result.end(), 1.0);
				return;
			}

			const double invCountM1 = 1.0 / (double)(count - 1);
			for (int i = 0; i < width; i++) {
				double d = runningVariances[i] * invCountM1;
				if (d <= 0.0 || !std::isfinite(d))
					d = 1.0;
				result[i] = sqrt(d);
			}
		}

		void GetClampedMeanAndInvStd(double maxMeanRange, double minStd, float* outMean, float* outInvStd) const {
			const double* mPtr = runningMeans.data();
			const double* vPtr = runningVariances.data();
			if (count < 2) {
				for (int i = 0; i < width; i++) {
					double m = RS_CLAMP(mPtr[i], -maxMeanRange, maxMeanRange);
					outMean[i] = (float)m;
					outInvStd[i] = (float)(1.0 / RS_MAX(1.0, minStd));
				}
				return;
			}
			const double invCountM1 = 1.0 / (double)(count - 1);
			for (int i = 0; i < width; i++) {
				double m = RS_CLAMP(mPtr[i], -maxMeanRange, maxMeanRange);
				double d = vPtr[i] * invCountM1;
				double s = (d <= 0.0 || !std::isfinite(d)) ? 1.0 : sqrt(d);
				outMean[i] = (float)m;
				outInvStd[i] = (float)(1.0 / RS_MAX(s, minStd));
			}
		}

		nlohmann::json ToJSON() const {
			nlohmann::json result = {};
			result["means"] = Utils::MakeJSONArray<double>(runningMeans);
			result["vars"] = Utils::MakeJSONArray<double>(runningVariances);
			result["count"] = count;
			return result;
		}

		void ReadFromJSON(const nlohmann::json& json) {
			const auto& meanNode = json.contains("means") ? json.at("means") : json.at("mean");
			const auto& varNode = json.contains("vars") ? json.at("vars") : json.at("var");
			auto loadedMeans = Utils::MakeVecFromJSON<double>(meanNode);
			auto loadedVars = Utils::MakeVecFromJSON<double>(varNode);
			if ((int)loadedMeans.size() != width || (int)loadedVars.size() != width) {
				RG_ERR_CLOSE(
					"BatchedWelfordStat::ReadFromJSON(): Size mismatch (expected " << width <<
					", got means=" << loadedMeans.size() << ", vars=" << loadedVars.size() << ")"
				);
			}
			for (int i = 0; i < width; i++) {
				if (!std::isfinite(loadedMeans[i]) || !std::isfinite(loadedVars[i]) || loadedVars[i] < 0.0)
					RG_ERR_CLOSE("BatchedWelfordStat::ReadFromJSON(): Invalid/negative stat entry at index " << i);
			}
			runningMeans = std::move(loadedMeans);
			runningVariances = std::move(loadedVars);
			int64_t c = json.at("count").get<int64_t>();
			if (c < 0)
				RG_ERR_CLOSE("BatchedWelfordStat::ReadFromJSON(): Negative sample count: " << c);
			count = c;
		}
	};
}