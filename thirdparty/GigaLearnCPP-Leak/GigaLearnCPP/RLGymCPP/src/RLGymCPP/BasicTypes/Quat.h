#pragma once
#include "../Framework.h"
namespace RLGC {
	struct Quat {
		float w, x, y, z;

		Quat() {
			w = 1;
			x = y = z = 0;
		}

		Quat(float w, float x, float y, float z) :
			w(w), x(x), y(y), z(z) {
		}

		static Quat FromRotMat(const RotMat& rotMat);
		RotMat ToRotMat() const;
	};
}