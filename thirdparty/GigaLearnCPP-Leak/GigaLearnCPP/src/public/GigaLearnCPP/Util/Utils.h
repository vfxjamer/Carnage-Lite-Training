#pragma once

#include "../Framework.h"

#include <nlohmann/json.hpp>

namespace GGL {
	namespace Utils {
		template <typename T>
		nlohmann::json MakeJSONArray(const std::vector<T>& list) {
			auto result = nlohmann::json::array();

			for (T v : list) {
				if constexpr (std::is_floating_point_v<T>) {
					if (!std::isfinite(v))
						RG_ERR_CLOSE("MakeJSONArray(): Refusing to serialize non-finite value into JSON (list size: " << list.size() << ")");
				}
				result.push_back(v);
			}

			return result;
		}

		template <typename T>
		std::vector<T> MakeVecFromJSON(const nlohmann::json& json) {
			return json.get<std::vector<T>>();
		}

		std::set<int64_t> FindNumberedDirs(std::filesystem::path basePath);

		template <typename T>
		std::string NumToStr(T val) {
			// https://stackoverflow.com/a/7277333
			class comma_numpunct : public std::numpunct<char>
			{
			protected:
				virtual char do_thousands_sep() const {
					return ',';
				}

				virtual std::string do_grouping() const {
					return "\03";
				}
			};
			static std::locale commaLocale(std::locale(), new comma_numpunct());

			std::stringstream stream;
			stream.imbue(commaLocale);

			if constexpr (std::is_integral_v<T>) {
				if (val >= (T)1e11 || (std::is_signed_v<T> && val <= (T)-1e11))
					stream << std::scientific << (double)val;
				else
					stream << val;
			} else {
				double absVal = std::abs((double)val);
				if ((absVal < 1e-3 && absVal > 0.0) || absVal >= 1e11) {
					stream << std::scientific << val;
				} else if (std::isfinite((double)val) && absVal < 9e18 && (double)val == std::trunc((double)val)) {
					stream << (int64_t)val;
				} else {
					stream << std::fixed << std::setprecision(4) << val;
				}
			}

			return stream.str();
		}
	}
}