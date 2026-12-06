#include "BoostPadGrid.h"
#include <cmath>

RS_NS_START

void BoostPadGrid::CheckCollision(Car* car) {
	if (car->_internalState.isDemoed || car->_internalState.boost >= 100)
		return;

	const Vec carPosBT(car->_rigidBody.getWorldTransform().m_origin);
	if (!std::isfinite(carPosBT.x) || !std::isfinite(carPosBT.y) || !std::isfinite(carPosBT.z) || carPosBT.z > EXTENT_Z_BT)
		return;

	int indexX = (int)std::floor(carPosBT.x * INV_CELL_SIZE_X_BT) + (CELLS_X / 2);
	int indexY = (int)std::floor(carPosBT.y * INV_CELL_SIZE_Y_BT) + (CELLS_Y / 2);

	if ((unsigned)indexX >= (unsigned)CELLS_X)
		indexX = (indexX < 0) ? 0 : (CELLS_X - 1);
	if ((unsigned)indexY >= (unsigned)CELLS_Y)
		indexY = (indexY < 0) ? 0 : (CELLS_Y - 1);

	const CellNeighbors& nb = neighbors[indexX][indexY];
	for (int k = 0; k < nb.count; k++) {
		nb.pads[k]->_CheckCollidePos(car, carPosBT);
	}
}

void BoostPadGrid::Add(BoostPad* pad) {
	int indexX = (int)std::floor(pad->config.pos.x / CELL_SIZE_X) + (CELLS_X / 2);
	int indexY = (int)std::floor(pad->config.pos.y / CELL_SIZE_Y) + (CELLS_Y / 2);
	indexX = RS_CLAMP(indexX, 0, CELLS_X - 1);
	indexY = RS_CLAMP(indexY, 0, CELLS_Y - 1);

	BoostPad*& ptrInArray = pads[indexX][indexY];
	if (ptrInArray != NULL) {
		RS_ERR_CLOSE(
			"BoostPadGrid::Add(): Failed to add a boost pad where there already was one " <<
			"(old: " << ptrInArray->config.pos << ", new: " << pad->config.pos << ") -> " <<
			"[" << indexX << ", " << indexY << "]"
		);
	} else {
		ptrInArray = pad;
		for (int i = RS_MAX(indexX - 1, 0); i <= RS_MIN(indexX + 1, CELLS_X - 1); i++) {
			for (int j = RS_MAX(indexY - 1, 0); j <= RS_MIN(indexY + 1, CELLS_Y - 1); j++) {
				CellNeighbors& nb = neighbors[i][j];
				if (nb.count < 9)
					nb.pads[nb.count++] = pad;
			}
		}
	}
}

RS_NS_END