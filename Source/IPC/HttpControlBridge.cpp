#include "HttpControlBridge.h"

#include "httplib.h"

#include <chrono>
#if JUCE_WINDOWS
#include <process.h>
#else
#include <unistd.h>
#endif

namespace pitchnet::ipc
{
namespace
{

int currentProcessId()
{
#if JUCE_WINDOWS
    return static_cast<int>(_getpid());
#else
    return static_cast<int>(::getpid());
#endif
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

    auto result = juce::JSON::parse(juce::String::fromUTF8(req.body.data(), static_cast<int>(req.body.size())), outJson);
    if (result.failed())
    {
        outError = "Invalid JSON: " + result.getErrorMessage();
        return false;
    }
    return true;
}

} // namespace

HttpControlBridge::HttpControlBridge(IpcBridgeHost& hostIn, juce::File instancesDirectory)
    : host(hostIn),
      uuid(juce::Uuid().toDashedString()),
      instancesDir(std::move(instancesDirectory)),
      descriptorFile(instancesDir.getChildFile(uuid + ".json"))
{
}

HttpControlBridge::~HttpControlBridge()
{
    stop();
}

bool HttpControlBridge::start()
{
    if (running.load())
        return true;

    {
        std::lock_guard<std::mutex> lock(sharedState->mutex);
        sharedState->stopping = false;
    }

    server = std::make_unique<httplib::Server>();
    server->set_read_timeout(5, 0);
    server->set_write_timeout(5, 0);
    server->set_keep_alive_timeout(2);

    registerRoutes();

    const int port = server->bind_to_any_port("127.0.0.1");
    if (port <= 0)
    {
        server.reset();
        return false;
    }

    boundPort.store(port);
    running.store(true);

    writeDescriptorAtomic(captureMetadataOnMessageThread());

    serverThread = std::thread([this]() {
        if (server)
            server->listen_after_bind();
    });
    server->wait_until_ready();

    return true;
}

void HttpControlBridge::stop()
{
    const bool wasRunning = running.exchange(false);
    {
        std::lock_guard<std::mutex> lock(sharedState->mutex);
        sharedState->stopping = true;
    }
    sharedState->cv.notify_all();

    if (server)
        server->stop();

    if (serverThread.joinable())
        serverThread.join();

    // If stop() is called from a thread other than the message thread, wait for
    // any already-started message-thread callback to finish before tearing down.
    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    if (mm == nullptr || !mm->isThisTheMessageThread())
    {
        std::lock_guard<std::mutex> execLock(sharedState->messageExecMutex);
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

    writeDescriptorAtomic(captureMetadataOnMessageThread());
}

InstanceMetadata HttpControlBridge::captureMetadataOnMessageThread() const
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
    return meta;
}

void HttpControlBridge::writeDescriptorAtomic(const InstanceMetadata& meta)
{
    if (!instancesDir.exists())
        instancesDir.createDirectory();

    const auto tmpFile = instancesDir.getChildFile(uuid + ".json.tmp");
    const auto jsonText = juce::JSON::toString(metadataToJson(meta), false) + "\n";

    if (tmpFile.replaceWithText(jsonText, false, false, "\n"))
    {
        if (!tmpFile.moveFileTo(descriptorFile))
        {
            descriptorFile.replaceWithText(jsonText, false, false, "\n");
            tmpFile.deleteFile();
        }
    }
}

void HttpControlBridge::removeDescriptorFile()
{
    descriptorFile.deleteFile();
    instancesDir.getChildFile(uuid + ".json.tmp").deleteFile();
}

EngineResult HttpControlBridge::dispatchToMessageThread(std::function<EngineResult()> task)
{
    {
        std::lock_guard<std::mutex> lock(sharedState->mutex);
        if (sharedState->stopping)
            return {503, makeErrorJson("PitchNet instance is shutting down.")};
    }

    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    if (mm == nullptr)
        return {503, makeErrorJson("JUCE MessageManager is unavailable.")};

    if (mm->isThisTheMessageThread())
        return task();

    struct PendingCall
    {
        bool completed = false;
        EngineResult result{500, makeErrorJson("Internal dispatch error.")};
    };

    auto call = std::make_shared<PendingCall>();
    auto state = sharedState;

    juce::MessageManager::callAsync([state, call, fn = std::move(task)]() mutable {
        std::unique_lock<std::mutex> execLock(state->messageExecMutex);
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            if (state->stopping)
                return;
        }

        EngineResult res;
        try
        {
            res = fn();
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
            call->result = std::move(res);
            call->completed = true;
        }
        state->cv.notify_all();
    });

    std::unique_lock<std::mutex> lock(state->mutex);
    const bool finished = state->cv.wait_for(
        lock,
        std::chrono::seconds(5),
        [&]() { return call->completed || state->stopping; });

    if (state->stopping)
        return {503, makeErrorJson("PitchNet instance is shutting down.")};
    if (!finished)
        return {504, makeErrorJson("Timed out waiting for JUCE message thread.")};

    return std::move(call->result);
}

void HttpControlBridge::registerRoutes()
{
    server->Get("/state", [this](const httplib::Request&, httplib::Response& res) {
        auto result = dispatchToMessageThread([this]() -> EngineResult {
            return {200, NoteEditEngine::buildStateJson(host, host.getActiveProject())};
        });
        writeJsonResponse(res, result.statusCode, result.body);
    });

    server->Get("/notes", [this](const httplib::Request&, httplib::Response& res) {
        auto result = dispatchToMessageThread([this]() -> EngineResult {
            return {200, NoteEditEngine::buildNotesJson(host.getActiveProject())};
        });
        writeJsonResponse(res, result.statusCode, result.body);
    });

    server->Post("/notes/edit", [this](const httplib::Request& req, httplib::Response& res) {
        juce::var parsed;
        juce::String parseError;
        if (!parseRequestBodyJson(req, parsed, parseError))
        {
            writeJsonResponse(res, 400, makeErrorJson(parseError));
            return;
        }

        auto result = dispatchToMessageThread([this, parsed]() -> EngineResult {
            auto* project = host.getActiveProject();
            if (project == nullptr)
                return {409, makeErrorJson("No analyzed project is active in this PitchNet instance.")};

            return NoteEditEngine::applyEditBatch(
                *project,
                host.getActiveUndoManager(),
                parsed,
                [this, project](bool needsResynth) {
                    host.onProjectEdited(*project, needsResynth);
                });
        });
        writeJsonResponse(res, result.statusCode, result.body);
    });

    server->Post("/notes/quantize", [this](const httplib::Request& req, httplib::Response& res) {
        juce::var parsed;
        juce::String parseError;
        if (!parseRequestBodyJson(req, parsed, parseError))
        {
            writeJsonResponse(res, 400, makeErrorJson(parseError));
            return;
        }

        auto result = dispatchToMessageThread([this, parsed]() -> EngineResult {
            auto* project = host.getActiveProject();
            if (project == nullptr)
                return {409, makeErrorJson("No analyzed project is active in this PitchNet instance.")};

            return NoteEditEngine::applyQuantize(
                *project,
                host.getActiveUndoManager(),
                parsed,
                [this, project](bool needsResynth) {
                    host.onProjectEdited(*project, needsResynth);
                });
        });
        writeJsonResponse(res, result.statusCode, result.body);
    });

    server->Post("/capture/regions", [this](const httplib::Request& req, httplib::Response& res) {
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

        const auto& startVar = obj->getProperty("start_sample");
        const auto& endVar = obj->getProperty("end_sample");
        if ((!startVar.isInt() && !startVar.isInt64() && !startVar.isDouble()) ||
            (!endVar.isInt() && !endVar.isInt64() && !endVar.isDouble()))
        {
            writeJsonResponse(res, 400, makeErrorJson("Fields 'start_sample' and 'end_sample' must be integers."));
            return;
        }

        const auto startSample = static_cast<juce::int64>(startVar);
        const auto endSample = static_cast<juce::int64>(endVar);
        if (startSample < 0 || endSample <= startSample)
        {
            writeJsonResponse(res, 400, makeErrorJson("Expected 0 <= start_sample < end_sample."));
            return;
        }

        auto result = dispatchToMessageThread([this, startSample, endSample]() -> EngineResult {
            const auto cap = host.triggerCaptureRegion(startSample, endSample);
            if (!cap.ok)
                return {409, makeErrorJson(cap.error.isNotEmpty() ? cap.error : "Capture trigger failed.")};

            auto payload = std::make_unique<juce::DynamicObject>();
            payload->setProperty("ok", true);
            payload->setProperty("mode", cap.mode);
            payload->setProperty("start_sample", startSample);
            payload->setProperty("end_sample", endSample);
            return {200, juce::var(payload.release())};
        });
        writeJsonResponse(res, result.statusCode, result.body);
    });
}

} // namespace pitchnet::ipc
