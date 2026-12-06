#pragma once
#include "../BaseInc.h"

RS_NS_START

struct LinearPieceCurve {
	static constexpr int MAX_POINTS = 8;
	struct Point {
		float first = 0;
		float second = 0;
	};
	Point pts[MAX_POINTS] = {};
	int count = 0;

	constexpr LinearPieceCurve() = default;
	constexpr LinearPieceCurve(std::initializer_list<std::pair<float, float>> init) {
		for (const auto& kv : init) {
			if (count >= MAX_POINTS)
				break;
			int pos = count;
			while (pos > 0 && pts[pos - 1].first > kv.first) {
				pts[pos] = pts[pos - 1];
				pos--;
			}
			pts[pos] = { kv.first, kv.second };
			count++;
		}
	}

	inline float GetOutput(float input, float defaultOutput = 1) const {
		if (count <= 0)
			return defaultOutput;

		if (input <= pts[0].first)
			return pts[0].second;

		for (int i = 1; i < count; i++) {
			if (pts[i].first > input) {
				const Point& afterPair = pts[i];
				const Point& beforePair = pts[i - 1];
				float rangeBetween = afterPair.first - beforePair.first;
				float valDiffBetween = afterPair.second - beforePair.second;
				float linearInterpFactor = (input - beforePair.first) / rangeBetween;
				return beforePair.second + valDiffBetween * linearInterpFactor;
			}
		}

		return pts[count - 1].second;
	}
};

namespace Math {
	RSAPI btVector3 RoundVec(btVector3 vec, float precision);

	// NOTE: min is inclusive, max is exclusive
	// Seed will be used if not -1
	RSAPI int RandInt(int min, int max, int seed = -1);

	RSAPI float RandFloat(float min = 0, float max = 1);

	RSAPI std::default_random_engine& GetRandEngine();

	RSAPI float WrapNormalizeFloat(float val, float minmax);

	// Simulates aggressive UE3 rotator rounding when converting from a UE3 rotator to vector
	RSAPI Angle RoundAngleUE3(Angle ang);
}

RS_NS_END