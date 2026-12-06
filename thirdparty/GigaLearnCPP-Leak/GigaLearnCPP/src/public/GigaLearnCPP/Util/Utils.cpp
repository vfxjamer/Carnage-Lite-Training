#include "Utils.h"

std::set<int64_t> GGL::Utils::FindNumberedDirs(std::filesystem::path basePath) {
	std::set<int64_t> results = {};

	if (!std::filesystem::is_directory(basePath))
		return results;

	for (const auto& entry : std::filesystem::directory_iterator(basePath)) {
		if (entry.is_directory()) {
			std::string nameStr = entry.path().filename().string();
			if (nameStr.empty())
				continue;
			bool isNameAllNumbers = true;
			for (unsigned char c : nameStr) {
				if (!std::isdigit(c)) {
					isNameAllNumbers = false;
					break;
				}
			}
			if (!isNameAllNumbers)
				continue;

			try {
				results.insert(std::stoll(nameStr));
			} catch (...) {
				continue;
			}
		}
	}

	return results;
}