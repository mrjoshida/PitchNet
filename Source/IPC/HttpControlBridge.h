#pragma once

#include "IpcBridgeHost.h"
#include "IpcTypes.h"
#include "NoteEditEngine.h"

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

namespace httplib
{
class Server;
}

namespace pitchnet::ipc
{

/**
 * Localhost HTTP/JSON control bridge (Spec 1).
 *
 * - Binds strictly to 127.0.0.1:0 (OS-assigned ephemeral port).
 * - Publishes /tmp/pitchnet/instances/<uuid>.json on start and removes it cleanly on stop.
 * - Marshals all state reads and mutating edits onto JUCE's message thread via
 *   juce::MessageManager::callAsync with deadlock-free shutdown signaling.
 * - Zero audio-thread locks, I/O, or allocations.
 */
class HttpControlBridge
{
public:
    explicit HttpControlBridge(IpcBridgeHost& host,
                               juce::File instancesDirectory = getDefaultInstancesDir());
    ~HttpControlBridge();

    bool start();
    void stop();
    void refreshDescriptor();

    bool isRunning() const noexcept { return running.load(); }
    int getPort() const noexcept { return boundPort.load(); }
    const juce::String& getUuid() const noexcept { return uuid; }
    const juce::File& getDescriptorFile() const noexcept { return descriptorFile; }

private:
    struct SharedState
    {
        std::mutex mutex;
        std::condition_variable cv;
        bool stopping = false;
        std::mutex messageExecMutex;
    };

    void registerRoutes();
    void writeDescriptorAtomic(const InstanceMetadata& meta);
    void removeDescriptorFile();
    InstanceMetadata captureMetadataOnMessageThread() const;
    EngineResult dispatchToMessageThread(std::function<EngineResult()> task);

    IpcBridgeHost& host;
    juce::String uuid;
    juce::File instancesDir;
    juce::File descriptorFile;

    std::unique_ptr<httplib::Server> server;
    std::thread serverThread;
    std::atomic<bool> running{false};
    std::atomic<int> boundPort{0};
    std::shared_ptr<SharedState> sharedState = std::make_shared<SharedState>();

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(HttpControlBridge)
};

} // namespace pitchnet::ipc
