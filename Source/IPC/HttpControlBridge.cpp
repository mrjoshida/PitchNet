#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#endif

#include "HttpControlBridge.h"

#if !defined(_WIN32) && !defined(CPPHTTPLIB_USE_POLL)
#define CPPHTTPLIB_USE_POLL
#endif
#include "httplib.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <limits>
#include <vector>
#if JUCE_WINDOWS
#include <process.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace pitchnet::ipc
{
namespace
{

constexpr std::size_t kMaxPayloadBytes = 4u * 1024u * 1024u;

int currentProcessId()
{
#if JUCE_WINDOWS
    return static_cast<int>(_getpid());
#else
    return static_cast<int>(::getpid());
#endif
}

std::string toLowerAscii(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

bool isAllowedHostHeader(const std::string& hostHeader, int port)
{
    if (hostHeader.empty())
        return false;

    const std::string lowered = toLowerAscii(hostHeader);
    const std::string portStr = std::to_string(port);
    return lowered == "127.0.0.1" ||
           lowered == "localhost" ||
           lowered == ("127.0.0.1:" + portStr) ||
           lowered == ("localhost:" + portStr);
}

bool hasJsonContentType(const std::string& contentType)
{
    const std::string lowered = toLowerAscii(contentType);
    constexpr const char* kJsonPrefix = "application/json";
    constexpr std::size_t kLen = 16;
    if (lowered.size() < kLen || lowered.compare(0, kLen, kJsonPrefix) != 0)
        return false;
    if (lowered.size() == kLen)
        return true;
    const char next = lowered[kLen];
    return next == ';' || next == ' ' || next == '\t';
}

void writeJsonResponse(httplib::Response& res, int statusCode, const juce::var& payload)
{
    res.status = statusCode;
    res.set_content(juce::JSON::toString(payload, true).toStdString(), "application/json; charset=utf-8");
}

bool parseRequestBodyJson(const httplib::Request& req, juce::var& outJson, juce::String& outError)
{
    if (req.body.empty())
    {
        outError = "Request body is empty.";
        return false;
    }
    if (req.body.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        outError = "Request body is too large.";
        return false;
    }
    if (req.body.find('\0') != std::string::npos)
    {
        outError = "Request body contains embedded NUL bytes.";
        return false;
    }

    auto result = juce::JSON::parse(juce::String::fromUTF8(req.body.data(), static_cast<int>(req.body.size())), outJson);
    if (result.failed())
    {
        outError = "Invalid JSON: " + result.getErrorMessage();
        return false;
    }
    return true;
}

#if !JUCE_WINDOWS
bool ensureSafePosixDirectory(const juce::File& dir)
{
    const auto fullPath = dir.getFullPathName();
    if (fullPath.isEmpty())
        return false;

    // Collect missing suffix directories above instancesDir using stat() so OS-level
    // symlinks like macOS /tmp -> /private/tmp do not fail the walk, then create
    // missing directories with 0700 and lstat()-verify instancesDir itself (and
    // any parent named "pitchnet") is a real directory owned by geteuid().
    std::vector<juce::File> toCreate;
    juce::File cursor = dir;
    while (cursor != cursor.getParentDirectory())
    {
        struct stat st {};
        const auto cpath = cursor.getFullPathName().toStdString();
        if (::stat(cpath.c_str(), &st) == 0)
        {
            if (!S_ISDIR(st.st_mode))
                return false;
            break;
        }
        if (errno != ENOENT)
            return false;
        toCreate.push_back(cursor);
        cursor = cursor.getParentDirectory();
    }

    for (auto it = toCreate.rbegin(); it != toCreate.rend(); ++it)
    {
        const auto cpath = it->getFullPathName().toStdString();
        if (::mkdir(cpath.c_str(), 0700) != 0 && errno != EEXIST)
            return false;
    }

    const auto parent = dir.getParentDirectory();
    if (parent.getFileName() == "pitchnet")
    {
        struct stat parentSt {};
        const auto parentPath = parent.getFullPathName().toStdString();
        if (::lstat(parentPath.c_str(), &parentSt) != 0)
            return false;
        if (S_ISLNK(parentSt.st_mode) || !S_ISDIR(parentSt.st_mode) ||
            parentSt.st_uid != ::geteuid() || (parentSt.st_mode & 0022) != 0)
            return false;
    }

    struct stat finalSt {};
    const auto finalPath = fullPath.toStdString();
    if (::lstat(finalPath.c_str(), &finalSt) != 0)
        return false;
    if (S_ISLNK(finalSt.st_mode) || !S_ISDIR(finalSt.st_mode))
        return false;
    if (finalSt.st_uid != ::geteuid() || (finalSt.st_mode & 0022) != 0)
        return false;

    return true;
}

bool writeTextFilePosixNoFollow(const juce::File& dir,
                                const std::string& tmpName,
                                const std::string& finalName,
                                const std::string& contents)
{
    const auto dirPath = dir.getFullPathName().toStdString();
    const int dirFd = ::open(dirPath.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dirFd < 0)
        return false;

    struct stat dirSt {};
    if (::fstat(dirFd, &dirSt) != 0 ||
        !S_ISDIR(dirSt.st_mode) ||
        dirSt.st_uid != ::geteuid() ||
        (dirSt.st_mode & 0022) != 0)
    {
        ::close(dirFd);
        return false;
    }

    struct stat existingSt {};
    if (::fstatat(dirFd, finalName.c_str(), &existingSt, AT_SYMLINK_NOFOLLOW) == 0 &&
        S_ISLNK(existingSt.st_mode))
    {
        ::close(dirFd);
        return false;
    }

    const int fd = ::openat(dirFd, tmpName.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0)
    {
        ::close(dirFd);
        return false;
    }

    const char* ptr = contents.data();
    std::size_t remaining = contents.size();
    bool writeOk = true;
    while (remaining > 0)
    {
        const ssize_t written = ::write(fd, ptr, remaining);
        if (written < 0)
        {
            if (errno == EINTR)
                continue;
            writeOk = false;
            break;
        }
        ptr += written;
        remaining -= static_cast<std::size_t>(written);
    }

    if (::close(fd) != 0)
        writeOk = false;

    if (!writeOk)
    {
        ::unlinkat(dirFd, tmpName.c_str(), 0);
        ::close(dirFd);
        return false;
    }

    if (::renameat(dirFd, tmpName.c_str(), dirFd, finalName.c_str()) != 0)
    {
        ::unlinkat(dirFd, tmpName.c_str(), 0);
        ::close(dirFd);
        return false;
    }

    ::close(dirFd);
    return true;
}
#endif

bool isSafeUuidFilenameStem(const juce::String& stem)
{
    if (stem.isEmpty() || stem.length() > 128)
        return false;
    for (int i = 0; i < stem.length(); ++i)
    {
        const auto ch = stem[i];
        const bool ok = (ch >= 'a' && ch <= 'z') ||
                        (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') ||
                        ch == '-';
        if (!ok)
            return false;
    }
    return true;
}

} // namespace

HttpControlBridge::HttpControlBridge(IpcBridgeHost& hostIn,
                                     juce::File instancesDirectory,
                                     bool deferInitialDescriptorPublish,
                                     juce::String customUuid)
    : host(hostIn),
      uuid(isSafeUuidFilenameStem(customUuid) ? std::move(customUuid) : juce::Uuid().toDashedString()),
      instancesDir(std::move(instancesDirectory)),
      descriptorFile(instancesDir.getChildFile(uuid + ".json")),
      deferInitialPublish(deferInitialDescriptorPublish),
      refresherTarget(std::make_shared<RefresherTarget>())
{
    refresherTarget->owner = this;
}

HttpControlBridge::~HttpControlBridge()
{
    bridgeAlive->store(false);
    stop();
    refresherTarget->alive.store(false);
    {
        std::lock_guard<std::mutex> execLock(refresherTarget->execMutex);
        refresherTarget->owner = nullptr;
    }
}

bool HttpControlBridge::start()
{
    if (running.load())
        return true;

    auto newState = std::make_shared<SharedState>();
    {
        std::lock_guard<std::mutex> lock(statePtrMutex);
        sharedState = newState;
    }

    server = std::make_unique<httplib::Server>();
    server->new_task_queue = [] { return new httplib::ThreadPool(4, 16); };
    server->set_read_timeout(1, 0);
    server->set_write_timeout(2, 0);
    server->set_keep_alive_timeout(1);
    server->set_keep_alive_max_count(1);
    server->set_payload_max_length(kMaxPayloadBytes);

    const int port = server->bind_to_any_port("127.0.0.1");
    if (port <= 0)
    {
        server.reset();
        return false;
    }

    server->set_pre_routing_handler([port](const httplib::Request& req, httplib::Response& res) {
        if (req.get_header_value_count("Origin") > 0)
        {
            writeJsonResponse(res, 403, makeErrorJson("Cross-origin requests are forbidden."));
            return httplib::Server::HandlerResponse::Handled;
        }
        const auto hostCount = req.get_header_value_count("Host");
        if (hostCount > 1)
        {
            writeJsonResponse(res, 403, makeErrorJson("Duplicate Host headers are forbidden."));
            return httplib::Server::HandlerResponse::Handled;
        }
        if (hostCount == 0)
        {
            writeJsonResponse(res, 400, makeErrorJson("Host header is required."));
            return httplib::Server::HandlerResponse::Handled;
        }
        if (hostCount == 1 && !isAllowedHostHeader(req.get_header_value("Host"), port))
        {
            writeJsonResponse(res, 403, makeErrorJson("Invalid Host header."));
            return httplib::Server::HandlerResponse::Handled;
        }
        if (req.method == "POST")
        {
            if (req.get_header_value_count("Content-Type") != 1 ||
                !hasJsonContentType(req.get_header_value("Content-Type")))
            {
                writeJsonResponse(res, 415, makeErrorJson("Content-Type must be application/json."));
                return httplib::Server::HandlerResponse::Handled;
            }
            if (req.get_header_value_count("Transfer-Encoding") > 0)
            {
                writeJsonResponse(res, 411, makeErrorJson("Transfer-Encoding is not supported; Content-Length is required."));
                return httplib::Server::HandlerResponse::Handled;
            }
            const auto clCount = req.get_header_value_count("Content-Length");
            if (clCount == 0)
            {
                writeJsonResponse(res, 411, makeErrorJson("Content-Length is required for POST requests."));
                return httplib::Server::HandlerResponse::Handled;
            }
            if (clCount > 1)
            {
                writeJsonResponse(res, 400, makeErrorJson("Duplicate Content-Length headers are forbidden."));
                return httplib::Server::HandlerResponse::Handled;
            }
            const auto lenHeader = req.get_header_value("Content-Length");
            const bool allDigits = !lenHeader.empty() &&
                std::all_of(lenHeader.begin(), lenHeader.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
            if (!allDigits)
            {
                writeJsonResponse(res, 400, makeErrorJson("Invalid Content-Length header."));
                return httplib::Server::HandlerResponse::Handled;
            }
            try
            {
                std::size_t parsedPos = 0;
                const auto contentLen = std::stoull(lenHeader, &parsedPos);
                if (parsedPos != lenHeader.size())
                {
                    writeJsonResponse(res, 400, makeErrorJson("Invalid Content-Length header."));
                    return httplib::Server::HandlerResponse::Handled;
                }
                if (contentLen > kMaxPayloadBytes)
                {
                    writeJsonResponse(res, 413, makeErrorJson("Request payload exceeds maximum allowed size."));
                    return httplib::Server::HandlerResponse::Handled;
                }
            }
            catch (...)
            {
                writeJsonResponse(res, 400, makeErrorJson("Invalid Content-Length header."));
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    registerRoutes(*server, port);

    boundPort.store(port);

    auto* rawServer = server.get();
    try
    {
        serverThread = std::thread([rawServer]() {
            try
            {
                rawServer->listen_after_bind();
            }
            catch (...)
            {
                rawServer->decommission();
            }
        });
    }
    catch (...)
    {
        {
            std::lock_guard<std::mutex> lock(newState->mutex);
            newState->stopping = true;
            newState->alive.store(false);
        }
        newState->cv.notify_all();
        server.reset();
        boundPort.store(0);
        return false;
    }

    server->wait_until_ready();
    if (!server->is_running())
    {
        stop();
        return false;
    }

    running.store(true);

    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    const bool onMessageThread = (mm != nullptr && mm->isThisTheMessageThread());
    if (onMessageThread && !deferInitialPublish)
    {
        std::lock_guard<std::mutex> execLock(newState->messageExecMutex);
        if (host.shouldPublishDescriptor())
        {
            if (!writeDescriptorAtomic(captureMetadata(true)))
            {
                DBG("PitchNet IPC: failed to write safe descriptor file at " + descriptorFile.getFullPathName());
            }
        }
    }
    else
    {
        scheduleDescriptorRefresh();
    }

    return true;
}

void HttpControlBridge::stop()
{
    const bool wasRunning = running.exchange(false);
    std::shared_ptr<SharedState> state;
    {
        std::lock_guard<std::mutex> lock(statePtrMutex);
        state = sharedState;
    }

    if (state)
    {
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->stopping = true;
            state->alive.store(false);
        }
        state->cv.notify_all();
    }

    if (server)
        server->stop();

    if (serverThread.joinable())
        serverThread.join();

    // If stop() runs off the message thread, wait for any in-flight message-thread
    // dispatch or descriptor refresh callback to exit before teardown proceeds.
    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    if (state && (mm == nullptr || !mm->isThisTheMessageThread()))
    {
        std::lock_guard<std::mutex> execLock(state->messageExecMutex);
    }

    server.reset();
    boundPort.store(0);

    if (wasRunning || descriptorFile.existsAsFile())
        removeDescriptorFile();
}

void HttpControlBridge::refreshDescriptor()
{
    if (!running.load())
        return;

    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    if (mm == nullptr || !mm->isThisTheMessageThread())
    {
        refreshDescriptorAsync();
        return;
    }

    std::shared_ptr<SharedState> state;
    {
        std::lock_guard<std::mutex> lock(statePtrMutex);
        state = sharedState;
    }
    if (!state)
        return;

    std::lock_guard<std::mutex> execLock(state->messageExecMutex);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->stopping || !running.load())
            return;
    }

    if (!host.shouldPublishDescriptor())
    {
        removeDescriptorFile();
        return;
    }

    writeDescriptorAtomic(captureMetadata(true));
}

void HttpControlBridge::scheduleDescriptorRefresh()
{
    auto target = refresherTarget;
    if (!target || !target->alive.load())
        return;
    if (target->pending.exchange(true))
        return;
    if (juce::MessageManager::getInstanceWithoutCreating() == nullptr)
    {
        target->pending.store(false);
        return;
    }
    bool dispatched = false;
    try
    {
        dispatched = juce::MessageManager::callAsync([target]() {
            target->pending.store(false);
            std::lock_guard<std::mutex> execLock(target->execMutex);
            if (!target->alive.load() || target->owner == nullptr)
                return;
            target->owner->handleDescriptorRefresh();
        });
    }
    catch (...)
    {
        dispatched = false;
    }
    if (!dispatched)
        target->pending.store(false);
}

void HttpControlBridge::refreshDescriptorAsync()
{
    if (!running.load() || !refresherTarget->alive.load())
        return;
    scheduleDescriptorRefresh();
}

void HttpControlBridge::handleDescriptorRefresh()
{
    refreshDescriptor();
}

InstanceMetadata HttpControlBridge::captureMetadata(bool allowHostProjectLookup) const
{
    InstanceMetadata meta;
    meta.uuid = uuid;
    meta.pid = currentProcessId();
    meta.port = boundPort.load();
    meta.trackName = host.getTrackName();
    if (meta.trackName.isEmpty())
        meta.trackName = "PitchNet";
    meta.format = host.getPluginFormat();
    if (meta.format.isEmpty())
        meta.format = "Unknown";
    meta.sampleRate = host.getSampleRate();
    if (meta.sampleRate <= 0.0 || !std::isfinite(meta.sampleRate))
        meta.sampleRate = 44100.0;
    meta.role = host.getInstanceRole();
    if (meta.role.isEmpty())
        meta.role = "primary";
    meta.araBound = host.isAraBound();
    meta.araRoles = host.getAraRoles();
    meta.hasEditor = host.hasEditorOpen();
    if (allowHostProjectLookup)
    {
        auto* project = const_cast<IpcBridgeHost&>(host).getActiveProject();
        meta.hasProject = (project != nullptr && host.isActiveProjectHydratedForEditing());
        meta.noteCount = countNonRestNotes(project);
    }
    return meta;
}

bool HttpControlBridge::writeDescriptorAtomic(const InstanceMetadata& meta)
{
    std::lock_guard<std::mutex> fileLock(descriptorFileMutex);
    const auto jsonText = (juce::JSON::toString(metadataToJson(meta), false) + "\n").toStdString();
    if (jsonText == lastWrittenDescriptorJson &&
        descriptorFile.existsAsFile() &&
        descriptorFile.getSize() == static_cast<juce::int64>(lastWrittenDescriptorJson.size()))
        return true;

    const auto seq = tmpFileSeq.fetch_add(1) + 1;
    const auto tmpFile = instancesDir.getChildFile(uuid + "." + juce::String(seq) + ".tmp");

    bool ok = false;
#if !JUCE_WINDOWS
    if (!ensureSafePosixDirectory(instancesDir))
        return false;

    ok = writeTextFilePosixNoFollow(
        instancesDir,
        tmpFile.getFileName().toStdString(),
        descriptorFile.getFileName().toStdString(),
        jsonText);
#else
    if (!instancesDir.exists())
        instancesDir.createDirectory();

    const juce::String juceText = juce::String::fromUTF8(jsonText.data(), static_cast<int>(jsonText.size()));
    if (tmpFile.replaceWithText(juceText, false, false, "\n"))
    {
        if (tmpFile.moveFileTo(descriptorFile))
        {
            ok = true;
        }
        else
        {
            ok = descriptorFile.replaceWithText(juceText, false, false, "\n");
            tmpFile.deleteFile();
        }
    }
#endif
    if (ok)
        lastWrittenDescriptorJson = jsonText;
    return ok;
}

void HttpControlBridge::removeDescriptorFile()
{
    std::lock_guard<std::mutex> fileLock(descriptorFileMutex);
#if !JUCE_WINDOWS
    const auto parent = instancesDir.getParentDirectory();
    if (parent.getFileName() == "pitchnet")
    {
        struct stat parentSt {};
        const auto parentPath = parent.getFullPathName().toStdString();
        if (::lstat(parentPath.c_str(), &parentSt) != 0 ||
            S_ISLNK(parentSt.st_mode) || !S_ISDIR(parentSt.st_mode) ||
            parentSt.st_uid != ::geteuid() || (parentSt.st_mode & 0022) != 0)
        {
            lastWrittenDescriptorJson.clear();
            return;
        }
    }

    const auto dirPath = instancesDir.getFullPathName().toStdString();
    const int dirFd = ::open(dirPath.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dirFd >= 0)
    {
        struct stat dirSt {};
        if (::fstat(dirFd, &dirSt) == 0 &&
            S_ISDIR(dirSt.st_mode) &&
            dirSt.st_uid == ::geteuid() &&
            (dirSt.st_mode & 0022) == 0)
        {
            const auto fileName = descriptorFile.getFileName().toStdString();
            struct stat fileSt {};
            if (::fstatat(dirFd, fileName.c_str(), &fileSt, AT_SYMLINK_NOFOLLOW) == 0 &&
                !S_ISLNK(fileSt.st_mode) &&
                S_ISREG(fileSt.st_mode) &&
                fileSt.st_uid == ::geteuid())
            {
                ::unlinkat(dirFd, fileName.c_str(), 0);
            }
        }
        ::close(dirFd);
    }
#else
    descriptorFile.deleteFile();
#endif
    lastWrittenDescriptorJson.clear();
}

EditContext HttpControlBridge::makeEditContext(const std::shared_ptr<SharedState>&)
{
    EditContext ctx;
    ctx.timelineOffsetSeconds = host.getTimelineOffsetSeconds();
    ctx.isInteractiveDragActive = host.isInteractiveDragActive();
    const auto aliveFlag = bridgeAlive;
    ctx.hostAlive = aliveFlag;
    const auto regionKey = host.getActiveRegionKey();
    ctx.regionKey = regionKey;
    ctx.resolveProject = [this, aliveFlag, regionKey]() -> Project* {
        if (!aliveFlag->load())
            return nullptr;
        return host.getProjectForRegionKey(regionKey);
    };
    ctx.onChanged = [this, aliveFlag](Project& project, bool noteListChanged, bool needsResynth) {
        if (!aliveFlag->load())
            return;
        host.onProjectEdited(project, noteListChanged, needsResynth);
    };
    return ctx;
}

EngineResult HttpControlBridge::dispatchToMessageThread(
    std::function<EngineResult(const std::shared_ptr<SharedState>&)> task)
{
    std::shared_ptr<SharedState> state;
    {
        std::lock_guard<std::mutex> lock(statePtrMutex);
        state = sharedState;
    }

    if (!state)
        return {503, makeErrorJson("PitchNet instance is shutting down.")};

    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->stopping)
            return {503, makeErrorJson("PitchNet instance is shutting down.")};
    }

    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    if (mm == nullptr)
        return {503, makeErrorJson("JUCE MessageManager is unavailable.")};

    if (mm->isThisTheMessageThread())
        return task(state);

    struct PendingCall
    {
        bool completed = false;
        bool abandoned = false;
        EngineResult result{500, makeErrorJson("Internal dispatch error.")};
    };

    auto call = std::make_shared<PendingCall>();

    bool dispatched = false;
    try
    {
        dispatched = juce::MessageManager::callAsync([state, call, fn = std::move(task)]() mutable {
            std::unique_lock<std::mutex> execLock(state->messageExecMutex);
            {
                std::lock_guard<std::mutex> lock(state->mutex);
                if (state->stopping || call->abandoned)
                    return;
            }

            EngineResult res;
            try
            {
                res = fn(state);
            }
            catch (const std::exception& e)
            {
                res = {500, makeErrorJson(juce::String("Unhandled exception: ") + e.what())};
            }
            catch (...)
            {
                res = {500, makeErrorJson("Unhandled unknown exception.")};
            }

            {
                std::lock_guard<std::mutex> lock(state->mutex);
                if (call->abandoned)
                    return;
                call->result = std::move(res);
                call->completed = true;
            }
            state->cv.notify_all();
        });
    }
    catch (...)
    {
        dispatched = false;
    }

    if (!dispatched)
        return {503, makeErrorJson("Failed to dispatch request to JUCE message thread.")};

    std::unique_lock<std::mutex> lock(state->mutex);
    const bool finished = state->cv.wait_for(
        lock,
        std::chrono::seconds(5),
        [&]() { return call->completed || state->stopping; });

    if (state->stopping)
    {
        call->abandoned = true;
        return {503, makeErrorJson("PitchNet instance is shutting down.")};
    }
    if (!finished)
    {
        call->abandoned = true;
        return {504, makeErrorJson("Timed out waiting for JUCE message thread.")};
    }

    return std::move(call->result);
}

void HttpControlBridge::registerRoutes(httplib::Server& srv, int)
{
    srv.Get("/state", [this](const httplib::Request&, httplib::Response& res) {
        auto result = dispatchToMessageThread([this](const std::shared_ptr<SharedState>&) -> EngineResult {
            return {200, NoteEditEngine::buildStateJson(host, host.getActiveProject())};
        });
        writeJsonResponse(res, result.statusCode, result.body);
    });

    srv.Get("/notes", [this](const httplib::Request&, httplib::Response& res) {
        auto result = dispatchToMessageThread([this](const std::shared_ptr<SharedState>&) -> EngineResult {
            return {200, NoteEditEngine::buildNotesJson(host, host.getActiveProject())};
        });
        writeJsonResponse(res, result.statusCode, result.body);
    });

    srv.Post("/notes/edit", [this](const httplib::Request& req, httplib::Response& res) {
        juce::var parsed;
        juce::String parseError;
        if (!parseRequestBodyJson(req, parsed, parseError))
        {
            writeJsonResponse(res, 400, makeErrorJson(parseError));
            return;
        }

        auto result = dispatchToMessageThread([this, parsed](const std::shared_ptr<SharedState>& state) -> EngineResult {
            auto* project = host.getActiveProject();
            if (project == nullptr)
                return {409, makeErrorJson("No analyzed project is active in this PitchNet instance.")};
            if (!host.isActiveProjectHydratedForEditing())
                return {409, makeErrorJson("Active project audio is not yet hydrated; open the region or trigger analysis before editing.")};

            return NoteEditEngine::applyEditBatch(
                *project,
                host.getActiveUndoManager(),
                parsed,
                makeEditContext(state));
        });
        writeJsonResponse(res, result.statusCode, result.body);
    });

    srv.Post("/notes/quantize", [this](const httplib::Request& req, httplib::Response& res) {
        juce::var parsed;
        juce::String parseError;
        if (!parseRequestBodyJson(req, parsed, parseError))
        {
            writeJsonResponse(res, 400, makeErrorJson(parseError));
            return;
        }

        auto result = dispatchToMessageThread([this, parsed](const std::shared_ptr<SharedState>& state) -> EngineResult {
            auto* project = host.getActiveProject();
            if (project == nullptr)
                return {409, makeErrorJson("No analyzed project is active in this PitchNet instance.")};
            if (!host.isActiveProjectHydratedForEditing())
                return {409, makeErrorJson("Active project audio is not yet hydrated; open the region or trigger analysis before editing.")};

            return NoteEditEngine::applyQuantize(
                *project,
                host.getActiveUndoManager(),
                parsed,
                makeEditContext(state));
        });
        writeJsonResponse(res, result.statusCode, result.body);
    });

    srv.Post("/capture/regions", [this](const httplib::Request& req, httplib::Response& res) {
        juce::var parsed;
        juce::String parseError;
        if (!parseRequestBodyJson(req, parsed, parseError))
        {
            writeJsonResponse(res, 400, makeErrorJson(parseError));
            return;
        }

        auto* obj = parsed.getDynamicObject();
        if (obj == nullptr || !obj->hasProperty("start_sample") || !obj->hasProperty("end_sample"))
        {
            writeJsonResponse(res, 400, makeErrorJson("Fields 'start_sample' and 'end_sample' are required."));
            return;
        }

        juce::int64 startSample = 0;
        juce::int64 endSample = 0;
        if (!parseStrictInt64(obj->getProperty("start_sample"), startSample) ||
            !parseStrictInt64(obj->getProperty("end_sample"), endSample))
        {
            writeJsonResponse(res, 400, makeErrorJson("Fields 'start_sample' and 'end_sample' must be exact integers."));
            return;
        }

        if (startSample < 0 || endSample <= startSample)
        {
            writeJsonResponse(res, 400, makeErrorJson("Expected 0 <= start_sample < end_sample."));
            return;
        }

        auto result = dispatchToMessageThread([this, startSample, endSample](const std::shared_ptr<SharedState>&) -> EngineResult {
            const auto cap = host.triggerCaptureRegion(startSample, endSample);
            if (!cap.ok)
                return {409, makeErrorJson(cap.error.isNotEmpty() ? cap.error : "Capture trigger failed.")};

            auto payload = std::make_unique<juce::DynamicObject>();
            payload->setProperty("ok", true);
            payload->setProperty("mode", cap.mode);
            payload->setProperty("start_sample", startSample);
            payload->setProperty("end_sample", endSample);
            payload->setProperty("region_count", host.getRegionCount());
            return {200, juce::var(payload.release())};
        });
        writeJsonResponse(res, result.statusCode, result.body);
    });
}

} // namespace pitchnet::ipc
