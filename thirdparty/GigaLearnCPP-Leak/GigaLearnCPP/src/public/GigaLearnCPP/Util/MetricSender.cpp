#include "MetricSender.h"

#include "Timer.h"

#include <filesystem>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace py = pybind11;
using namespace GGL;

namespace {
	void EnsurePythonScriptsOnSysPath() {
		std::vector<std::filesystem::path> bases;
		std::error_code ec;

		const auto cwd = std::filesystem::current_path(ec);
		if (!ec && !cwd.empty()) {
			bases.push_back(cwd);
			bases.push_back(cwd / "build");
			bases.push_back(cwd / "thirdparty" / "GigaLearnCPP-Leak" / "GigaLearnCPP");
		}

		std::filesystem::path exePath;
#ifdef _WIN32
		char buf[MAX_PATH] = {};
		DWORD len = GetModuleFileNameA(NULL, buf, MAX_PATH);
		if (len > 0 && len < MAX_PATH)
			exePath = std::filesystem::path(buf);
#else
		char buf[4096] = {};
		ssize_t len = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
		if (len > 0) {
			buf[len] = '\0';
			exePath = std::filesystem::path(buf);
		}
#endif
		if (!exePath.empty()) {
			std::filesystem::path cur = exePath.parent_path();
			for (int i = 0; i < 4 && !cur.empty(); i++) {
				bases.push_back(cur);
				bases.push_back(cur / "thirdparty" / "GigaLearnCPP-Leak" / "GigaLearnCPP");
				if (!cur.has_parent_path() || cur.parent_path() == cur)
					break;
				cur = cur.parent_path();
			}
		}

		py::module_ sys = py::module_::import("sys");
		py::list sysPath = sys.attr("path").cast<py::list>();
		auto containsStr = [&](const std::string& s) {
			for (const auto& item : sysPath) {
				if (py::isinstance<py::str>(item) && item.cast<std::string>() == s)
					return true;
			}
			return false;
		};

		for (const auto& base : bases) {
			const auto candidate = base / "python_scripts" / "metric_receiver.py";
			if (!std::filesystem::exists(candidate, ec))
				continue;
			auto resolved = std::filesystem::weakly_canonical(base, ec);
			const std::string dirStr = (ec ? base : resolved).string();
			if (!dirStr.empty() && !containsStr(dirStr))
				sysPath.attr("insert")(0, dirStr);
		}
	}
}

GGL::MetricSender::MetricSender(std::string _projectName, std::string _groupName, std::string _runName, std::string runID) :
	projectName(_projectName), groupName(_groupName), runName(_runName) {

	RG_LOG("Initializing MetricSender...");

	try {
		EnsurePythonScriptsOnSysPath();
		pyMod = py::module::import("python_scripts.metric_receiver");
	} catch (std::exception& e) {
		RG_ERR_CLOSE("MetricSender: Failed to import metrics receiver, exception: " << e.what());
	}

	try {
		auto returedRunID = pyMod.attr("init")(PY_EXEC_PATH, projectName, groupName, runName, runID);
		curRunID = returedRunID.cast<std::string>();
		RG_LOG(" > " << (runID.empty() ? "Starting" : "Continuing") << " run with ID : \"" << curRunID << "\"...");

	} catch (std::exception& e) {
		RG_ERR_CLOSE("MetricSender: Failed to initialize in Python, exception: " << e.what());
	}

	RG_LOG(" > MetricSender initalized.");
}

void GGL::MetricSender::Send(const Report& report) {
	py::dict reportDict = {};

	for (auto& pair : report.data)
		reportDict[pair.first.c_str()] = pair.second;

	try {
		pyMod.attr("add_metrics")(reportDict);
	} catch (std::exception& e) {
		RG_ERR_CLOSE("MetricSender: Failed to add metrics, exception: " << e.what());
	}
}

GGL::MetricSender::~MetricSender() {
	
}