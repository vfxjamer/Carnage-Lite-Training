#include "MathTypes.h"

#include "../Math.h"

RS_NS_START

//////////////////////////////////////

Angle Angle::FromRotMat(RotMat mat) {
	Angle result;

	// TODO: Don't use btMatrix3x3
	btMatrix3x3 bulletMat = mat;
	bulletMat.getEulerYPR(result.yaw, result.pitch, result.roll);
	result.pitch *= -1;
	result.roll *= -1;
	return result;
}

RotMat Angle::ToRotMat() const {
	// TODO: Don't use btMatrix3x3
	btMatrix3x3 mat;
	mat.setEulerYPR(yaw, -pitch, -roll);
	return mat;
}

RSAPI Angle Angle::FromVec(const Vec& forward) {
	float yaw, pitch;

	if (abs(forward.y) > FLT_EPSILON || abs(forward.x) > FLT_EPSILON) {
		yaw = atan2f(forward.y, forward.x);

		float dist2D = sqrtf(forward.x * forward.x + forward.y * forward.y);
		pitch = -atan2f(-forward.z, dist2D);
	} else {
		yaw = 0;
		if (forward.z > FLT_EPSILON) {
			pitch = M_PI / 2;
		} else if (forward.z < -FLT_EPSILON) {
			pitch = -M_PI / 2;
		} else {
			pitch = 0;
		}
	}

	return Angle(yaw, pitch, 0);
}

Vec Angle::GetForwardVec() const {
	float
		cp = cosf(-pitch),
		cy = cosf(yaw),
		sy = sinf(yaw),
		sp = sinf(-pitch);

	return Vec(cp * cy, cp * sy, -sp);
}

void Angle::NormalizeFix() {
	yaw = Math::WrapNormalizeFloat(yaw, M_PI);
	pitch = Math::WrapNormalizeFloat(pitch, M_PI / 2);
	roll = Math::WrapNormalizeFloat(roll, M_PI);
}

RS_NS_END