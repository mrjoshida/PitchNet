#include "SharedNoteSummaryBus.h"

#include <algorithm>

namespace pitchnet::ghost
{

SharedNoteSummaryBus& SharedNoteSummaryBus::getInstance()
{
    static SharedNoteSummaryBus instance;
    return instance;
}

SharedNoteSummaryBus::~SharedNoteSummaryBus()
{
    std::lock_guard<std::mutex> lifeLock(lifetimeToken->mutex);
    lifetimeToken->alive = false;
    lifetimeToken->bus = nullptr;
}

SharedNoteSummaryBus::ScopedListener::~ScopedListener()
{
    reset();
}

SharedNoteSummaryBus::ScopedListener::ScopedListener(ScopedListener&& other) noexcept
    : lifetime(std::move(other.lifetime)), record(std::move(other.record))
{
}

SharedNoteSummaryBus::ScopedListener&
SharedNoteSummaryBus::ScopedListener::operator=(ScopedListener&& other) noexcept
{
    if (this != &other)
    {
        reset();
        lifetime = std::move(other.lifetime);
        record = std::move(other.record);
    }
    return *this;
}

void SharedNoteSummaryBus::ScopedListener::reset()
{
    auto targetLifetime = std::move(lifetime);
    auto targetRecord = std::move(record);

    if (!targetRecord)
        return;

    targetRecord->alive.store(false, std::memory_order_release);
    if (targetLifetime)
    {
        std::lock_guard<std::mutex> lifeLock(targetLifetime->mutex);
        if (targetLifetime->alive && targetLifetime->bus != nullptr)
            targetLifetime->bus->removeListenerRecord(targetRecord);
    }

    std::lock_guard<std::recursive_mutex> execLock(targetRecord->execMutex);
    targetRecord->callback.reset();
}

SharedNoteSummaryBus::ScopedListener
SharedNoteSummaryBus::addListener(std::function<void()> callback)
{
    if (!callback)
        return {};

    auto rec = std::make_shared<ScopedListener::Record>();
    rec->callback = std::make_shared<const std::function<void()>>(std::move(callback));
    {
        std::lock_guard<std::mutex> lock(busMutex);
        listeners.push_back(rec);
    }
    return ScopedListener(lifetimeToken, std::move(rec));
}

void SharedNoteSummaryBus::removeListenerRecord(
    const std::shared_ptr<ScopedListener::Record>& record)
{
    std::lock_guard<std::mutex> lock(busMutex);
    listeners.erase(
        std::remove_if(listeners.begin(), listeners.end(),
                       [&record](const std::shared_ptr<ScopedListener::Record>& item) {
                           return item == record;
                       }),
        listeners.end());
}

std::uint64_t SharedNoteSummaryBus::publishSnapshot(SharedTrackSnapshot snapshot)
{
    if (snapshot.instanceId.isEmpty())
        return 0;

    if (snapshot.isStub)
    {
        removeInstance(snapshot.instanceId);
        return 0;
    }

    normalizeSnapshotNotes(snapshot);
    if (snapshot.trackName.isEmpty())
        snapshot.trackName = "PitchNet";
    if (!snapshot.hasHostColour && snapshot.colour.isTransparent())
        snapshot.colour = pickGhostTrackColour(snapshot.instanceId);

    std::uint64_t rev = 0;
    std::vector<std::shared_ptr<ScopedListener::Record>> targets;
    {
        std::lock_guard<std::mutex> lock(busMutex);
        rev = ++nextRevision;
        snapshot.revision = rev;
        auto immutable = std::make_shared<const SharedTrackSnapshot>(std::move(snapshot));
        snapshots[immutable->instanceId] = std::move(immutable);
        targets = listeners;
    }

    notifyListeners(std::move(targets));
    return rev;
}

bool SharedNoteSummaryBus::updateTrackMetadata(
    const juce::String& instanceId,
    const juce::String& trackName,
    std::optional<juce::Colour> hostColour)
{
    if (instanceId.isEmpty())
        return false;

    std::vector<std::shared_ptr<ScopedListener::Record>> targets;
    bool updated = false;
    {
        std::lock_guard<std::mutex> lock(busMutex);
        auto it = snapshots.find(instanceId);
        if (it == snapshots.end() || !it->second)
            return false;

        SharedTrackSnapshot copy = *it->second;
        const juce::String nextName =
            trackName.isNotEmpty()
                ? trackName
                : (copy.trackName.isNotEmpty() ? copy.trackName : "PitchNet");
        const bool nextHasHost = hostColour.has_value();
        const juce::Colour nextColour =
            nextHasHost ? *hostColour : pickGhostTrackColour(instanceId);
        if (copy.trackName == nextName &&
            copy.hasHostColour == nextHasHost &&
            copy.colour == nextColour)
        {
            return true;
        }

        copy.trackName = nextName;
        copy.hasHostColour = nextHasHost;
        copy.colour = nextColour;
        copy.revision = ++nextRevision;
        it->second = std::make_shared<const SharedTrackSnapshot>(std::move(copy));
        targets = listeners;
        updated = true;
    }

    if (updated)
        notifyListeners(std::move(targets));
    return true;
}

void SharedNoteSummaryBus::removeInstance(const juce::String& instanceId)
{
    if (instanceId.isEmpty())
        return;

    std::vector<std::shared_ptr<ScopedListener::Record>> targets;
    bool erased = false;
    {
        std::lock_guard<std::mutex> lock(busMutex);
        const auto count = snapshots.erase(instanceId);
        if (count > 0)
        {
            ++nextRevision;
            targets = listeners;
            erased = true;
        }
    }

    if (erased)
        notifyListeners(std::move(targets));
}

std::vector<std::shared_ptr<const SharedTrackSnapshot>>
SharedNoteSummaryBus::getSiblingSnapshots(const juce::String& excludeInstanceId) const
{
    std::vector<std::shared_ptr<const SharedTrackSnapshot>> result;
    {
        std::lock_guard<std::mutex> lock(busMutex);
        result.reserve(snapshots.size());
        for (const auto& [id, snap] : snapshots)
        {
            if (!snap || snap->isStub)
                continue;
            if (excludeInstanceId.isNotEmpty() && id == excludeInstanceId)
                continue;
            result.push_back(snap);
        }
    }

    std::sort(result.begin(), result.end(),
              [](const std::shared_ptr<const SharedTrackSnapshot>& a,
                 const std::shared_ptr<const SharedTrackSnapshot>& b) {
                  const int cmp = a->trackName.compareIgnoreCase(b->trackName);
                  if (cmp != 0)
                      return cmp < 0;
                  return a->instanceId < b->instanceId;
              });
    return result;
}

std::shared_ptr<const SharedTrackSnapshot>
SharedNoteSummaryBus::getSnapshot(const juce::String& instanceId) const
{
    std::lock_guard<std::mutex> lock(busMutex);
    auto it = snapshots.find(instanceId);
    return it != snapshots.end() ? it->second : nullptr;
}

std::uint64_t SharedNoteSummaryBus::getRevision() const noexcept
{
    std::lock_guard<std::mutex> lock(busMutex);
    return nextRevision;
}

void SharedNoteSummaryBus::notifyListeners(
    std::vector<std::shared_ptr<ScopedListener::Record>> targets)
{
    auto* mm = juce::MessageManager::getInstanceWithoutCreating();
    const bool dispatchAsync = (mm != nullptr && !mm->isThisTheMessageThread());

    for (auto& rec : targets)
    {
        if (!rec || !rec->alive.load(std::memory_order_acquire))
            continue;

        if (dispatchAsync)
        {
            if (rec->pending.exchange(true))
                continue;
            bool dispatched = false;
            try
            {
                dispatched = juce::MessageManager::callAsync([rec]() {
                    rec->pending.store(false, std::memory_order_release);
                    std::lock_guard<std::recursive_mutex> execLock(rec->execMutex);
                    auto fn = rec->callback;
                    if (rec->alive.load(std::memory_order_acquire) && fn && *fn)
                        (*fn)();
                });
            }
            catch (...)
            {
                dispatched = false;
            }
            if (!dispatched)
                rec->pending.store(false, std::memory_order_release);
        }
        else
        {
            std::lock_guard<std::recursive_mutex> execLock(rec->execMutex);
            auto fn = rec->callback;
            if (rec->alive.load(std::memory_order_acquire) && fn && *fn)
                (*fn)();
        }
    }
}

} // namespace pitchnet::ghost
