#include "SuspensionCollisionGrid.h"

#include "../../../libsrc/bullet3-3.24/BulletCollision/NarrowPhaseCollision/btRaycastCallback.h"
#include "../../../libsrc/bullet3-3.24/BulletCollision/CollisionShapes/btBvhTriangleMeshShape.h"

RS_NS_START

// Quick virtual btTriangleCallback child class to simply check if any triangles are processed
struct BoolHitTriangleCallback : public btTriangleCallback {

	bool hit = false;
	
	BoolHitTriangleCallback() {}
	virtual void processTriangle(btVector3* triangle, int partId, int triangleIndex) {
		hit = true;
	}
};

template <bool LIGHT>
void _SetupWorldCollision(SuspensionCollisionGrid& grid, const std::vector<btBvhTriangleMeshShape*>& triMeshShapes) {

	int totalCellsWithin = 0;
	int totalCellsBled = 0;
	BoolHitTriangleCallback boolCallback = BoolHitTriangleCallback();

	Vec cellSizeBT = grid.GetCellSize<LIGHT>() * UU_TO_BT;

	// Enable cell.worldCollision for all cells that contain one or more triangle mesh's geometry
	for (btBvhTriangleMeshShape* triMeshShape : triMeshShapes) {	
		btVector3 rbMinBT, rbMaxBT;
		triMeshShape->getAabb(btTransform(), rbMinBT, rbMaxBT);

		for (int i = 0; i < grid.CELL_AMOUNT_X[LIGHT]; i++) {

			Vec
				cellPlaneMinBT = grid.GetCellMin<LIGHT>(i, 0, 0) * UU_TO_BT,
				cellPlaneMaxBT = grid.GetCellMin<LIGHT>(i, grid.CELL_AMOUNT_Y[LIGHT] - 1, grid.CELL_AMOUNT_Z[LIGHT] - 1) * UU_TO_BT + cellSizeBT;

			boolCallback.hit = false;
			triMeshShape->processAllTriangles(&boolCallback, cellPlaneMinBT, cellPlaneMaxBT);
			if (boolCallback.hit) {
				for (int j = 0; j < grid.CELL_AMOUNT_Y[LIGHT]; j++) {

					Vec
						cellColumnMinBT = grid.GetCellMin<LIGHT>(i, j, 0) * UU_TO_BT,
						cellColumnMaxBT = grid.GetCellMin<LIGHT>(i, j, grid.CELL_AMOUNT_Z[LIGHT] - 1) * UU_TO_BT + cellSizeBT;

					boolCallback.hit = false;
					triMeshShape->processAllTriangles(&boolCallback, cellColumnMinBT, cellColumnMaxBT);

					if (boolCallback.hit) {
						for (int k = 0; k < grid.CELL_AMOUNT_Z[LIGHT]; k++) {

							SuspensionCollisionGrid::Cell& cell = grid.Get<LIGHT>(i, j, k);

							if (!cell.worldCollision) {

								Vec
									cellMinBT = grid.GetCellMin<LIGHT>(i, j, k) * UU_TO_BT,
									cellMaxBT = cellMinBT + cellSizeBT;

								boolCallback.hit = false;
								triMeshShape->processAllTriangles(&boolCallback, cellMinBT, cellMaxBT);
								if (boolCallback.hit) {
									cell.worldCollision = true;
									totalCellsWithin++;
								}
							}
						}
					}
				}
			}
		}
	}

	SuspensionCollisionGrid clone = SuspensionCollisionGrid(grid.gameMode, grid.lightMem);
	clone.Allocate();

	// Make cell.worldCollision bleed to all surrounding cells
	for (int i = 0; i < grid.CELL_AMOUNT_X[LIGHT]; i++) {
		for (int j = 0; j < grid.CELL_AMOUNT_Y[LIGHT]; j++) {
			for (int k = 0; k < grid.CELL_AMOUNT_Z[LIGHT]; k++) {

				SuspensionCollisionGrid::Cell& cell = grid.Get<LIGHT>(i, j, k);
				if (cell.worldCollision) {
					for (int i2 = -1; i2 < 2; i2++) {
						for (int j2 = -1; j2 < 2; j2++) {
							for (int k2 = -1; k2 < 2; k2++) {

								SuspensionCollisionGrid::Cell& otherCell = clone.Get<LIGHT>(
									RS_CLAMP(i + i2, 0, grid.CELL_AMOUNT_X[LIGHT] - 1),
									RS_CLAMP(j + j2, 0, grid.CELL_AMOUNT_Y[LIGHT] - 1),
									RS_CLAMP(k + k2, 0, grid.CELL_AMOUNT_Z[LIGHT] - 1)
								);

								if (!otherCell.worldCollision)
									totalCellsBled++;
								otherCell.worldCollision = true;
							}
						}
					}
				}
			}
		}
	}

	grid = clone;

	RS_LOG(
		"SuspensionCollisionGrid::Setup(): Built suspension collision grid, " <<
		totalCellsWithin << "/" << grid.CELL_AMOUNT_TOTAL[LIGHT] << " cells contain world collision meshes, " <<
		"bled to an additional " << totalCellsBled << " surrounding cells."
	);
}

void SuspensionCollisionGrid::SetupWorldCollision(const std::vector<btBvhTriangleMeshShape*>& triMeshShapes) {
	if (lightMem) {
		_SetupWorldCollision<true>(*this, triMeshShapes);
	} else {
		_SetupWorldCollision<false>(*this, triMeshShapes);
	}
}

template <bool LIGHT>
btCollisionObject* _CastSuspensionRay(
	SuspensionCollisionGrid& grid, btVehicleRaycaster* raycaster, 
	Vec start, Vec end, const btCollisionObject* ignoreObj, btVehicleRaycaster::btVehicleRaycasterResult& result
) {
	const SuspensionCollisionGrid::Cell& cell = grid.GetCellFromPos<LIGHT>(start * BT_TO_UU);

	if (cell.worldCollision) {
		return (btCollisionObject*)raycaster->castRay(start, end, ignoreObj, result);
	}

	// Fast dynamic AABB overlap filter (skips self via ignoreObj)
	const float segMinX = RS_MIN(start.x, end.x), segMaxX = RS_MAX(start.x, end.x);
	const float segMinY = RS_MIN(start.y, end.y), segMaxY = RS_MAX(start.y, end.y);
	const float segMinZ = RS_MIN(start.z, end.z), segMaxZ = RS_MAX(start.z, end.z);
	for (const auto& dyn : grid.dynamicAabbs) {
		if (dyn.obj == ignoreObj)
			continue;
		if (segMaxX >= dyn.min.x() && segMinX <= dyn.max.x() &&
			segMaxY >= dyn.min.y() && segMinY <= dyn.max.y() &&
			segMaxZ >= dyn.min.z() && segMinZ <= dyn.max.z()) {
			return (btCollisionObject*)raycaster->castRay(start, end, ignoreObj, result);
		}
	}

	if (cell.dynamicCollision) {
		return (btCollisionObject*)raycaster->castRay(start, end, ignoreObj, result);
	} else {
		// Fall back if ray start is already outside or on the boundary planes
		if (start.z <= 0.f || start.z >= grid.cache.height_bt ||
			abs(start.x) >= grid.cache.extentX_bt ||
			(grid.gameMode == GameMode::HOOPS && abs(start.y) >= grid.cache.extentY_bt)) {
			return (btCollisionObject*)raycaster->castRay(start, end, ignoreObj, result);
		}

		Vec delta = end - start;
		float dist = delta.Length();

		if (dist <= FLT_EPSILON)
			return NULL;

		Vec dir = delta / dist;

		float distToPlane = FLT_MAX;
		Vec planeNormal;
		if (end.z <= 0) {
			if (dir.z < -FLT_EPSILON) {
				constexpr float groundHitZ = 5.96e-8f;
				float d = (groundHitZ - start.z) / dir.z;
				if (d >= 0.f && d < distToPlane) {
					distToPlane = d;
					planeNormal = Vec(0, 0, 1);
				}
			}
		} else if (end.z >= grid.cache.height_bt) {
			if (dir.z > FLT_EPSILON) {
				float d = (grid.cache.height_bt - start.z) / dir.z;
				if (d >= 0.f && d < distToPlane) {
					distToPlane = d;
					planeNormal = Vec(0, 0, -1);
				}
			}
		} else {
			if (abs(dir.x) > FLT_EPSILON && RS_SGN(dir.x) == RS_SGN(start.x) && abs(end.x) >= grid.cache.extentX_bt) {
				float d = (grid.cache.extentX_bt - abs(start.x)) / abs(dir.x);
				if (d >= 0.f && d < distToPlane) {
					distToPlane = d;
					planeNormal = Vec(-RS_SGN(start.x), 0, 0);
				}
			}

			if (grid.gameMode == GameMode::HOOPS && abs(dir.y) > FLT_EPSILON && RS_SGN(dir.y) == RS_SGN(start.y) && abs(end.y) >= grid.cache.extentY_bt) {
				float d = (grid.cache.extentY_bt - abs(start.y)) / abs(dir.y);
				if (d >= 0.f && d < distToPlane) {
					distToPlane = d;
					planeNormal = Vec(0, -RS_SGN(start.y), 0);
				}
			}
		}

		if (distToPlane < dist) {
			result.m_distFraction = distToPlane / dist;
			result.m_hitPointInWorld = start + dir * distToPlane;
			result.m_hitNormalInWorld = planeNormal;
			return grid.defaultWorldCollisionRB;
		} else {
			return NULL;
		}
	}
}

btCollisionObject* SuspensionCollisionGrid::CastSuspensionRay(btVehicleRaycaster* raycaster, Vec start, Vec end, const btCollisionObject* ignoreObj, btVehicleRaycaster::btVehicleRaycasterResult& result) {
	if (lightMem) {
		return _CastSuspensionRay<true>(*this, raycaster, start, end, ignoreObj, result);
	} else {
		return _CastSuspensionRay<false>(*this, raycaster, start, end, ignoreObj, result);
	}
}

RS_NS_END