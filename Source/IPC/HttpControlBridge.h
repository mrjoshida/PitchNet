#pragma once

#include "IpcBridgeHost.h"
#include "IpcTypes.h"
#include "NoteEditEngine.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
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
 *   juce::MessageManager::callAsync with timeout-abandonment and deadlock-free teardown.
 * - Zero audio-thread locks, I/O, or allocations.
 */
class HttpControlBridge
{
public:
    explicit HttpControlBridge(IpcBridgeHost& host,
                               juce::File instancesDirectory = getDefaultInstancesDir(),
                               bool deferInitialDescriptorPublish = false);
    ~HttpControlBridge();

    bool start();
    void stop();
    void refreshDescriptor();
    void refreshDescriptorAsync();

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
        std::atomic<bool> alive{true};
        std::mutex messageExecMutex;
    };

    struct RefresherTarget
    {
        std::mutex execMutex;
        std::atomic<bool> alive{true};
        HttpControlBridge* owner = nullptr;
    };

    class DescriptorRefresher final : private juce::AsyncUpdater
    {
    public:
        explicit DescriptorRefresher(std::shared_ptr<RefresherTarget> targetIn)
            : target(std::move(targetIn)) {}
        void trigger()
        {
            if (target->alive.load())
                triggerAsyncUpdate();
        }
        void cancel() { cancelPendingUpdate(); }

    private:
        void handleAsyncUpdate() override
        {
            auto t = target;
            std::lock_guard<std::mutex> execLock(t->execMutex);
            if (!t->alive.load() || t->owner == nullptr)
                return;
            t->owner->handleDescriptorRefresh();
        }
        std::shared_ptr<RefresherTarget> target;
    };

    void registerRoutes(httplib::Server& srv, int port);
    void handleDescriptorRefresh();
    bool writeDescriptorAtomic(const InstanceMetadata& meta);
    void removeDescriptorFile();
    InstanceMetadata captureMetadata(bool allowHostProjectLookup) const;
    EngineResult dispatchToMessageThread(std::function<EngineResult(const std::shared_ptr<SharedState>&)> task);
    EditContext makeEditContext(const std::shared_ptr<SharedState>& state);

    IpcBridgeHost& host;
    juce::String uuid;
    juce::File instancesDir;
    juce::File descriptorFile;

    std::unique_ptr<httplib::Server> server;
    std::thread serverThread;
    std::atomic<bool> running{false};
    std::atomic<int> boundPort{0};
    std::atomic<std::uint64_t> tmpFileSeq{0};
    std::mutex descriptorFileMutex;
    std::string lastWrittenDescriptorJson;
    std::mutex statePtrMutex;
    std::shared_ptr<SharedState> sharedState = std::make_shared<SharedState>();
    bool deferInitialPublish = false;
    std::shared_ptr<RefresherTarget> refresherTarget;
    DescriptorRefresher descriptorRefresher;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(HttpControlBridge)
};

} // namespace pitchnet::ipc
