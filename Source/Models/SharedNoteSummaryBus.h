#pragma once

#include "GhostNoteOverlay.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace pitchnet::ghost
{

/**
 * In-process immutable note-summary bus for multi-instance ghost-note overlays.
 *
 * Threading contract:
 * - Never call from the real-time audio thread.
 * - `busMutex` protects only internal maps/lists and is never held while invoking listeners.
 * - Listeners receive notifications on JUCE's message thread when a MessageManager exists
 *   (or synchronously on the calling thread in headless tests with no MessageManager).
 */
class SharedNoteSummaryBus
{
public:
    SharedNoteSummaryBus() = default;
    ~SharedNoteSummaryBus() = default;

    static SharedNoteSummaryBus& getInstance();

    class ScopedListener
    {
    public:
        ScopedListener() = default;
        ~ScopedListener();

        ScopedListener(const ScopedListener&) = delete;
        ScopedListener& operator=(const ScopedListener&) = delete;

        ScopedListener(ScopedListener&& other) noexcept;
        ScopedListener& operator=(ScopedListener&& other) noexcept;

        void reset();
        bool isActive() const noexcept { return bus != nullptr && record != nullptr; }

    private:
        friend class SharedNoteSummaryBus;
        struct Record
        {
            std::recursive_mutex execMutex;
            std::atomic<bool> alive{true};
            std::atomic<bool> pending{false};
            std::function<void()> callback;
        };

        ScopedListener(SharedNoteSummaryBus* busIn, std::shared_ptr<Record> recordIn) noexcept
            : bus(busIn), record(std::move(recordIn))
        {
        }

        SharedNoteSummaryBus* bus = nullptr;
        std::shared_ptr<Record> record;
    };

    ScopedListener addListener(std::function<void()> callback);

    std::uint64_t publishSnapshot(SharedTrackSnapshot snapshot);
    void updateTrackMetadata(const juce::String& instanceId,
                             const juce::String& trackName,
                             std::optional<juce::Colour> hostColour);
    void removeInstance(const juce::String& instanceId);

    std::vector<std::shared_ptr<const SharedTrackSnapshot>>
    getSiblingSnapshots(const juce::String& excludeInstanceId) const;
    std::shared_ptr<const SharedTrackSnapshot>
    getSnapshot(const juce::String& instanceId) const;
    std::uint64_t getRevision() const noexcept;

private:
    void removeListenerRecord(const std::shared_ptr<ScopedListener::Record>& record);
    void notifyListeners(std::vector<std::shared_ptr<ScopedListener::Record>> targets);

    mutable std::mutex busMutex;
    std::map<juce::String, std::shared_ptr<const SharedTrackSnapshot>> snapshots;
    std::vector<std::shared_ptr<ScopedListener::Record>> listeners;
    std::uint64_t nextRevision = 0;

    SharedNoteSummaryBus(const SharedNoteSummaryBus&) = delete;
    SharedNoteSummaryBus& operator=(const SharedNoteSummaryBus&) = delete;
};

} // namespace pitchnet::ghost
