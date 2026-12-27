#include "MultiRegionCaptureManager.h"

#include "../../Models/Project.h"
#include "../../Utils/AudioResampler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>

namespace pitchnet::capture
{
namespace
{

constexpr std::int64_t kMaxBufferSamples =
    static_cast<std::int64_t>(std::numeric_limits<int>::max() / sizeof(float));
constexpr int kMaxChannels = 32;
constexpr double kMinSampleRate = 8000.0;
constexpr double kMaxSampleRate = 384000.0;
constexpr size_t kReadChunkBytes = 16u * 1024u * 1024u;

struct ResampledSpan
{
    std::int64_t startSample = 0;
    std::int64_t numSamples = 0;
};

constexpr double kMaxExactFloatSample = 9007199254740992.0; // 2^53

bool withinSampleJitter(std::int64_t a, std::int64_t b, std::uint64_t maxDiff = 1) noexcept
{
    const auto ua = static_cast<std::uint64_t>(a);
    const auto ub = static_cast<std::uint64_t>(b);
    return ((a >= b) ? (ua - ub) : (ub - ua)) <= maxDiff;
}

std::optional<std::int64_t> secondsToSamplesSafe(double seconds, double sampleRate) noexcept
{
    if (!std::isfinite(seconds) || !std::isfinite(sampleRate) || sampleRate <= 0.0)
        return std::nullopt;
    const double prod = seconds * sampleRate;
    if (!std::isfinite(prod) || prod < -kMaxExactFloatSample || prod > kMaxExactFloatSample)
        return std::nullopt;
    return static_cast<std::int64_t>(std::llround(prod));
}

ResampledSpan computeMonotonicResampledSpan(double startSec,
                                            double endSec,
                                            double targetRate,
                                            std::int64_t prevEndSample) noexcept
{
    const std::int64_t roundedStart =
        static_cast<std::int64_t>(std::llround(startSec * targetRate));
    const std::int64_t s0 = std::max<std::int64_t>({0, prevEndSample, roundedStart});
    const std::int64_t roundedEnd =
        static_cast<std::int64_t>(std::llround(endSec * targetRate));
    const std::int64_t s1 = std::max<std::int64_t>(s0 + 1, roundedEnd);
    return ResampledSpan{s0, s1 - s0};
}

std::int64_t computeBudgetSamples(double sampleRate, int maxSeconds) noexcept
{
    if (!std::isfinite(sampleRate) || sampleRate <= 0.0 || maxSeconds <= 0)
        return 0;
    const double raw = sampleRate * static_cast<double>(maxSeconds);
    if (!std::isfinite(raw) || raw >= static_cast<double>(kMaxBufferSamples))
        return kMaxBufferSamples;
    return std::max<std::int64_t>(1, static_cast<std::int64_t>(std::llround(raw)));
}

std::atomic<size_t>& leakedRuntimeCount() noexcept
{
    static std::atomic<size_t> count{0};
    return count;
}

} // namespace

void MultiRegionCaptureManager::retainLeakedRuntime(
    std::shared_ptr<const SparsePlaybackTimeline> current,
    std::vector<std::shared_ptr<const SparsePlaybackTimeline>>& retired,
    std::unique_ptr<AudioRuntimeControl> control)
{
    struct Entry
    {
        std::vector<std::shared_ptr<const SparsePlaybackTimeline>> snapshots;
        std::unique_ptr<AudioRuntimeControl> control;
    };
    struct Store
    {
        std::mutex mutex;
        std::vector<Entry> entries;
    };
    static auto* store = new Store();

    std::lock_guard<std::mutex> lock(store->mutex);
    for (auto it = store->entries.begin(); it != store->entries.end();)
    {
        if (!it->control ||
            (it->control->playbackInFlight.load(std::memory_order_seq_cst) == 0 &&
             it->control->captureInFlight.load(std::memory_order_seq_cst) == 0))
        {
            it = store->entries.erase(it);
        }
        else
        {
            ++it;
        }
    }

    if (current || !retired.empty() || control)
    {
        Entry entry;
        if (current)
            entry.snapshots.push_back(std::move(current));
        for (auto& snap : retired)
        {
            if (snap)
                entry.snapshots.push_back(std::move(snap));
        }
        retired.clear();
        entry.control = std::move(control);
        store->entries.push_back(std::move(entry));
    }
    leakedRuntimeCount().store(store->entries.size(), std::memory_order_release);
}

void MultiRegionCaptureManager::sweepLeakedRuntimes()
{
    if (leakedRuntimeCount().load(std::memory_order_acquire) == 0)
        return;
    std::vector<std::shared_ptr<const SparsePlaybackTimeline>> empty;
    retainLeakedRuntime(nullptr, empty, nullptr);
}

namespace
{

std::int64_t maxTimelineSamplesForRate(double sampleRate) noexcept
{
    if (!std::isfinite(sampleRate) || sampleRate <= 0.0)
        return 0;
    return static_cast<std::int64_t>(
        std::llround(sampleRate * 3600.0 * MultiRegionCaptureManager::kMaxTimelineHours));
}

bool isValidSampleRate(double sr) noexcept
{
    return std::isfinite(sr) && sr >= kMinSampleRate && sr <= kMaxSampleRate;
}

void ensureBufferCapacity(juce::AudioBuffer<float>& buffer,
                          int minChannels,
                          std::int64_t currentValidSamples,
                          std::int64_t requiredSamples,
                          std::int64_t maxGrowthSamples = kMaxBufferSamples)
{
    const int targetChannels = std::max(buffer.getNumChannels(), std::max(1, minChannels));
    const std::int64_t clampedReq = std::max<std::int64_t>(1, std::min(requiredSamples, kMaxBufferSamples));
    if (buffer.getNumChannels() >= targetChannels &&
        static_cast<std::int64_t>(buffer.getNumSamples()) >= clampedReq)
    {
        return;
    }

    const std::int64_t effectiveCap =
        (maxGrowthSamples > 0)
            ? std::min(kMaxBufferSamples, std::max(clampedReq, maxGrowthSamples))
            : kMaxBufferSamples;
    std::int64_t grownSamples = std::max<std::int64_t>(static_cast<std::int64_t>(buffer.getNumSamples()), 1024);
    while (grownSamples < clampedReq)
    {
        if (grownSamples >= effectiveCap / 2)
        {
            grownSamples = effectiveCap;
            break;
        }
        grownSamples *= 2;
    }
    grownSamples = std::min(effectiveCap, std::max(grownSamples, clampedReq));

    juce::AudioBuffer<float> next(targetChannels, static_cast<int>(grownSamples));
    next.clear();

    const int copyChannels = std::min(buffer.getNumChannels(), targetChannels);
    const int copySamples = static_cast<int>(
        std::min<std::int64_t>(currentValidSamples, buffer.getNumSamples()));
    if (copyChannels > 0 && copySamples > 0)
    {
        for (int ch = 0; ch < targetChannels; ++ch)
            next.copyFrom(ch, 0, buffer, std::min(ch, copyChannels - 1), 0, copySamples);
    }
    buffer = std::move(next);
}

juce::AudioBuffer<float> sliceExactBuffer(const juce::AudioBuffer<float>& src,
                                          std::int64_t startOffset,
                                          std::int64_t numSamples)
{
    const int channels = src.getNumChannels();
    if (channels <= 0 || numSamples <= 0 || startOffset < 0 ||
        startOffset >= static_cast<std::int64_t>(src.getNumSamples()))
    {
        return {};
    }
    const int count = static_cast<int>(
        std::min<std::int64_t>(numSamples, static_cast<std::int64_t>(src.getNumSamples()) - startOffset));
    juce::AudioBuffer<float> out(channels, count);
    for (int ch = 0; ch < channels; ++ch)
        out.copyFrom(ch, 0, src, ch, static_cast<int>(startOffset), count);
    return out;
}

bool readExactBytes(juce::InputStream& in, void* dest, size_t byteCount)
{
    if (byteCount == 0)
        return true;
    auto* ptr = static_cast<std::uint8_t*>(dest);
    size_t remaining = byteCount;
    while (remaining > 0)
    {
        const int chunk = static_cast<int>(std::min(remaining, kReadChunkBytes));
        if (in.read(ptr, chunk) != chunk)
            return false;
        ptr += chunk;
        remaining -= static_cast<size_t>(chunk);
    }
    return true;
}

struct InFlightGuard
{
    std::atomic<int>& counter;
    explicit InFlightGuard(std::atomic<int>& c) noexcept : counter(c)
    {
        counter.fetch_add(1, std::memory_order_seq_cst);
    }
    ~InFlightGuard() noexcept
    {
        counter.fetch_sub(1, std::memory_order_seq_cst);
    }
};

} // namespace

MultiRegionCaptureManager::MultiRegionCaptureManager()
{
    runtimeControl->descRing.resize(kDescRingCapacity);
    runtimeControl->descFifo.setTotalSize(kDescRingCapacity);
    runtimeControl->sampleRing.setSize(1, 1);
    runtimeControl->sampleFifo.setTotalSize(1);
}

bool MultiRegionCaptureManager::waitForAudioIdle(std::chrono::milliseconds timeout) const noexcept
{
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while ((runtimeControl->playbackInFlight.load(std::memory_order_seq_cst) > 0 ||
            runtimeControl->captureInFlight.load(std::memory_order_seq_cst) > 0) &&
           std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::yield();
    }
    return runtimeControl->playbackInFlight.load(std::memory_order_seq_cst) == 0 &&
           runtimeControl->captureInFlight.load(std::memory_order_seq_cst) == 0;
}

MultiRegionCaptureManager::~MultiRegionCaptureManager()
{
    runtimeControl->preparing.store(true, std::memory_order_seq_cst);
    transitionControlToIdleNextGen();
    runtimeControl->finalizeRequestGeneration.store(0, std::memory_order_release);
    runtimeControl->activePlaybackPtr.store(nullptr, std::memory_order_seq_cst);
    const bool audioIdle = waitForAudioIdle(std::chrono::milliseconds(50));
    std::lock_guard<std::mutex> pubLock(publishMutex);
    if (!audioIdle ||
        runtimeControl->playbackInFlight.load(std::memory_order_seq_cst) > 0 ||
        runtimeControl->captureInFlight.load(std::memory_order_seq_cst) > 0)
    {
        retainLeakedRuntime(std::move(currentSnapshot), retiredSnapshots,
                            std::move(runtimeControl));
        retiredSnapshotCount.store(0, std::memory_order_release);
    }
    else
    {
        currentSnapshot.reset();
        retiredSnapshots.clear();
        retiredSnapshotCount.store(0, std::memory_order_release);
        sweepLeakedRuntimes();
    }
}

std::uint64_t MultiRegionCaptureManager::allocateGenerationLocked() noexcept
{
    if (nextRegionGeneration >= kMaxSafeGeneration)
    {
        std::uint64_t seq = 1;
        for (auto& [key, r] : regions)
        {
            juce::ignoreUnused(key);
            r.generation = seq++;
        }
        nextRegionGeneration = seq;
    }
    return ++nextRegionGeneration;
}

std::uint64_t MultiRegionCaptureManager::transitionControlToIdleNextGen(std::uint64_t* outPrevCtrl) noexcept
{
    std::uint64_t ctrl = runtimeControl->captureControl.load(std::memory_order_acquire);
    for (;;)
    {
        const std::uint64_t nextGen = controlGen(ctrl) + 1;
        const std::uint64_t nextCtrl = makeControl(nextGen, CaptureState::Idle, false);
        if (runtimeControl->captureControl.compare_exchange_weak(ctrl, nextCtrl,
                                                                 std::memory_order_acq_rel,
                                                                 std::memory_order_acquire))
        {
            if (outPrevCtrl != nullptr)
                *outPrevCtrl = ctrl;
            return nextGen;
        }
    }
}

void MultiRegionCaptureManager::updateAtomicMetricsLocked() noexcept
{
    atomicRegionCount.store(regions.size(), std::memory_order_release);
    atomicTotalCapturedSamples.store(computeTotalSamplesLocked(), std::memory_order_release);
}

std::uint64_t MultiRegionCaptureManager::getFinalizeRequestGeneration() const noexcept
{
    const auto req = runtimeControl->finalizeRequestGeneration.load(std::memory_order_acquire);
    if (req == 0)
        return 0;
    const auto ctrl = runtimeControl->captureControl.load(std::memory_order_acquire);
    return (controlState(ctrl) == CaptureState::Capturing && req == controlGen(ctrl)) ? req : 0;
}

bool MultiRegionCaptureManager::shouldFinalize() const noexcept
{
    return getFinalizeRequestGeneration() != 0;
}

void MultiRegionCaptureManager::setMaxCaptureSeconds(int seconds)
{
    std::lock_guard<std::mutex> ctrlLock(controlMutex);
    const int clamped = std::max(1, std::min(seconds, 3600));
    maxCaptureSecondsConfig.store(clamped, std::memory_order_release);
    const double sr = captureSampleRateAtomic.load(std::memory_order_acquire);
    if (isValidSampleRate(sr))
        maxTotalCapturedSamples.store(computeBudgetSamples(sr, clamped),
                                      std::memory_order_release);
}

bool MultiRegionCaptureManager::prepare(double sampleRate,
                                        int numChannels,
                                        int maxBlockSize,
                                        int maxCaptureSeconds,
                                        double ringSeconds,
                                        const std::function<void()>& onAudioIdle,
                                        bool* outDrainedFinalized,
                                        bool* outFinalizedTargeted)
{
    if (outDrainedFinalized != nullptr)
        *outDrainedFinalized = false;
    if (outFinalizedTargeted != nullptr)
        *outFinalizedTargeted = false;
    if (!isValidSampleRate(sampleRate))
        return false;

    std::lock_guard<std::mutex> ctrlLock(controlMutex);

    const int safeChannels = juce::jlimit(1, kMaxChannels, numChannels);
    const int safeBlockSize = juce::jlimit(64, 1048576, maxBlockSize);
    const int safeMaxSeconds = std::max(1, std::min(maxCaptureSeconds, 3600));
    const double safeRingSeconds = std::max(0.25, std::min(ringSeconds, 30.0));

    // Quiesce new playback entries and block concurrent publishPlaybackSnapshot()
    // before waiting; if audio stays busy past timeout, restore activePlaybackPtr
    // and return false without clobbering capture state or rings.
    {
        std::lock_guard<std::mutex> pubLock(publishMutex);
        runtimeControl->preparing.store(true, std::memory_order_seq_cst);
        runtimeControl->activePlaybackPtr.store(nullptr, std::memory_order_seq_cst);
    }
    // Rely on runtimeControl->preparing to block new audio entries during the
    // quiesce wait so a timeout leaves captureControl, target*, and buffered
    // FIFO chunks untouched.
    if (!waitForAudioIdle(std::chrono::milliseconds(50)))
    {
        std::lock_guard<std::mutex> pubLock(publishMutex);
        runtimeControl->preparing.store(false, std::memory_order_seq_cst);
        runtimeControl->activePlaybackPtr.store(currentSnapshot.get(), std::memory_order_seq_cst);
        return false;
    }

    if (onAudioIdle)
        onAudioIdle();

    std::uint64_t prevCtrl = 0;
    transitionControlToIdleNextGen(&prevCtrl);
    const bool wasComplete = controlState(prevCtrl) == CaptureState::Complete;
    runtimeControl->finalizeRequestGeneration.store(0, std::memory_order_release);
    runtimeControl->targetRangeActive.store(false, std::memory_order_release);

    bool shouldPublish = false;
    std::uint64_t preparedEpoch = 0;
    {
        std::lock_guard<std::mutex> lock(regionsMutex);

        if (wasComplete)
        {
            drainFifoLocked(nullptr, /*discardAll=*/false, controlGen(prevCtrl));
            if (outDrainedFinalized != nullptr)
                *outDrainedFinalized = true;
            if (outFinalizedTargeted != nullptr)
                *outFinalizedTargeted = controlTargeted(prevCtrl);
        }

        if (!regions.empty() && isValidSampleRate(captureSampleRate) &&
            !juce::approximatelyEqual(captureSampleRate, sampleRate))
        {
            const std::int64_t maxHostTimeline = maxTimelineSamplesForRate(sampleRate);
            const std::int64_t newBudget = computeBudgetSamples(sampleRate, safeMaxSeconds);
            const std::int64_t resampleBudget =
                newBudget > 0
                    ? std::min<std::int64_t>(kMaxBufferSamples,
                                             newBudget + static_cast<std::int64_t>(regions.size()))
                    : 0;
            std::map<std::int64_t, CaptureRegion> resampledMap;
            std::int64_t prevEnd = 0;
            std::int64_t totalResampled = 0;
            for (auto& [key, region] : regions)
            {
                juce::ignoreUnused(key);
                if (region.validSamples <= 0)
                    continue;

                const double startSec = region.startSeconds();
                const double endSec = region.endSeconds();
                const auto exactRaw = sliceExactBuffer(region.rawAudio, 0, region.validSamples);
                if (exactRaw.getNumSamples() <= 0)
                    continue;

                const auto span = computeMonotonicResampledSpan(startSec, endSec, sampleRate, prevEnd);
                if (span.numSamples <= 0 || span.numSamples > kMaxBufferSamples)
                    continue;
                if (resampleBudget > 0 && totalResampled + span.numSamples > resampleBudget)
                    break;
                if (maxHostTimeline > 0 &&
                    (span.startSample >= maxHostTimeline ||
                     span.numSamples > maxHostTimeline - span.startSample))
                {
                    continue;
                }

                CaptureRegion next;
                next.sampleRate = sampleRate;
                next.rawAudio = AudioResampler::resample(
                    exactRaw, region.sampleRate, sampleRate, static_cast<int>(span.numSamples));
                next.validSamples = next.rawAudio.getNumSamples();
                if (next.validSamples <= 0)
                    continue;
                if (resampleBudget > 0 && totalResampled + next.validSamples > resampleBudget)
                    break;
                next.startSample = span.startSample;
                if (maxHostTimeline > 0 &&
                    (next.startSample >= maxHostTimeline ||
                     next.validSamples > maxHostTimeline - next.startSample))
                {
                    continue;
                }
                if (region.hasProcessedAudio())
                {
                    const auto exactProc = sliceExactBuffer(
                        region.processedAudio, 0,
                        std::min<std::int64_t>(region.validSamples,
                                               region.processedAudio.getNumSamples()));
                    if (exactProc.getNumSamples() > 0)
                    {
                        next.processedAudio = AudioResampler::resample(
                            exactProc, region.sampleRate, sampleRate,
                            static_cast<int>(next.validSamples));
                    }
                }
                next.dirty = region.dirty;
                next.allowShortDrop = region.allowShortDrop;
                next.generation = allocateGenerationLocked();
                prevEnd = next.startSample + next.validSamples;
                totalResampled += next.validSamples;
                resampledMap[next.startSample] = std::move(next);
            }
            regions = std::move(resampledMap);
            snapshotEpoch.fetch_add(1, std::memory_order_acq_rel);
            contentRevision.fetch_add(1, std::memory_order_release);
        }

        shouldPublish = !regions.empty();
        captureSampleRate = sampleRate;
        captureSampleRateAtomic.store(sampleRate, std::memory_order_release);
        preparedChannels = safeChannels;
        prepared = true;
        maxCaptureSecondsConfig.store(safeMaxSeconds, std::memory_order_release);
        maxTotalCapturedSamples.store(computeBudgetSamples(sampleRate, safeMaxSeconds),
                                      std::memory_order_release);

        {
            const int ringSamples = std::max(
                safeBlockSize * 8,
                std::max(32768, static_cast<int>(std::llround(sampleRate * safeRingSeconds))));
            runtimeControl->sampleRing.setSize(safeChannels, ringSamples);
            runtimeControl->sampleRing.clear();
            runtimeControl->sampleFifo.setTotalSize(ringSamples);
            runtimeControl->sampleFifo.reset();

            runtimeControl->descRing.assign(kDescRingCapacity, ChunkDesc{});
            runtimeControl->descFifo.setTotalSize(kDescRingCapacity);
            runtimeControl->descFifo.reset();

            runtimeControl->audioExpectedHostPos.reset();
            runtimeControl->audioFallbackCursor = 0;
            runtimeControl->playbackReadPosition = 0;
            runtimeControl->playbackReadPositionValid = false;
        }
        updateAtomicMetricsLocked();
        preparedEpoch = snapshotEpoch.load(std::memory_order_acquire);
    }

    reclaimRetiredSnapshots();
    {
        std::lock_guard<std::mutex> pubLock(publishMutex);
        runtimeControl->preparing.store(false, std::memory_order_seq_cst);
        const auto liveEpoch = snapshotEpoch.load(std::memory_order_acquire);
        if (liveEpoch != preparedEpoch)
        {
            shouldPublish = true;
        }
        else if (!shouldPublish && publishedSnapshotEpoch <= preparedEpoch)
        {
            publishedSnapshotEpoch = preparedEpoch;
            if (currentSnapshot)
                retiredSnapshots.push_back(std::move(currentSnapshot));
            runtimeControl->activePlaybackPtr.store(nullptr, std::memory_order_seq_cst);
            if (runtimeControl->playbackInFlight.load(std::memory_order_seq_cst) == 0)
                retiredSnapshots.clear();
            retiredSnapshotCount.store(retiredSnapshots.size(), std::memory_order_release);
        }
    }
    if (shouldPublish)
        publishPlaybackSnapshot(sampleRate);
    return true;
}

void MultiRegionCaptureManager::armCapture(bool* outDrainedFinalized,
                                           bool* outFinalizedTargeted)
{
    if (outDrainedFinalized != nullptr)
        *outDrainedFinalized = false;
    if (outFinalizedTargeted != nullptr)
        *outFinalizedTargeted = false;
    std::lock_guard<std::mutex> ctrlLock(controlMutex);
    std::uint64_t prevCtrl = 0;
    const std::uint64_t idleGen = transitionControlToIdleNextGen(&prevCtrl);
    const bool wasComplete = controlState(prevCtrl) == CaptureState::Complete;
    if (wasComplete)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
        while (runtimeControl->captureInFlight.load(std::memory_order_seq_cst) > 0 &&
               std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::yield();
        }
        {
            std::lock_guard<std::mutex> lock(regionsMutex);
            drainFifoLocked(nullptr, /*discardAll=*/false, controlGen(prevCtrl));
        }
        if (outDrainedFinalized != nullptr)
            *outDrainedFinalized = true;
        if (outFinalizedTargeted != nullptr)
            *outFinalizedTargeted = controlTargeted(prevCtrl);
    }
    else
    {
        std::lock_guard<std::mutex> lock(regionsMutex);
        drainFifoLocked(nullptr, /*discardAll=*/true, idleGen);
    }
    runtimeControl->finalizeRequestGeneration.store(0, std::memory_order_release);
    runtimeControl->targetRangeActive.store(false, std::memory_order_release);
    lastArmWasTargetedRange.store(false, std::memory_order_release);
    std::uint64_t expected = makeControl(idleGen, CaptureState::Idle, false);
    const std::uint64_t desired = makeControl(idleGen + 1, CaptureState::WaitingForAudio, false);
    runtimeControl->captureControl.compare_exchange_strong(
        expected, desired, std::memory_order_acq_rel, std::memory_order_acquire);
}

bool MultiRegionCaptureManager::armCaptureRange(std::int64_t startSample,
                                                std::int64_t endSample,
                                                bool* outDrainedFinalized,
                                                bool* outFinalizedTargeted)
{
    if (outDrainedFinalized != nullptr)
        *outDrainedFinalized = false;
    if (outFinalizedTargeted != nullptr)
        *outFinalizedTargeted = false;
    if (startSample < 0 || endSample <= startSample)
        return false;

    std::lock_guard<std::mutex> ctrlLock(controlMutex);
    const double sr = captureSampleRateAtomic.load(std::memory_order_acquire);
    const std::int64_t maxSpan = maxTotalCapturedSamples.load(std::memory_order_acquire);
    const std::int64_t maxTimeline = maxTimelineSamplesForRate(sr);
    if (maxSpan > 0 && (endSample - startSample) > maxSpan)
        return false;
    if (maxTimeline > 0 && endSample > maxTimeline)
        return false;

    std::uint64_t prevCtrl = 0;
    const std::uint64_t idleGen = transitionControlToIdleNextGen(&prevCtrl);
    const bool wasComplete = controlState(prevCtrl) == CaptureState::Complete;
    if (wasComplete)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
        while (runtimeControl->captureInFlight.load(std::memory_order_seq_cst) > 0 &&
               std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::yield();
        }
        {
            std::lock_guard<std::mutex> lock(regionsMutex);
            drainFifoLocked(nullptr, /*discardAll=*/false, controlGen(prevCtrl));
        }
        if (outDrainedFinalized != nullptr)
            *outDrainedFinalized = true;
        if (outFinalizedTargeted != nullptr)
            *outFinalizedTargeted = controlTargeted(prevCtrl);
    }
    else
    {
        std::lock_guard<std::mutex> lock(regionsMutex);
        drainFifoLocked(nullptr, /*discardAll=*/true, idleGen);
    }
    runtimeControl->finalizeRequestGeneration.store(0, std::memory_order_release);
    runtimeControl->targetStartSample.store(startSample, std::memory_order_release);
    runtimeControl->targetEndSample.store(endSample, std::memory_order_release);
    runtimeControl->targetRangeActive.store(true, std::memory_order_release);
    lastArmWasTargetedRange.store(true, std::memory_order_release);
    std::uint64_t expected = makeControl(idleGen, CaptureState::Idle, false);
    const std::uint64_t desired = makeControl(idleGen + 1, CaptureState::WaitingForAudio, true);
    const bool armed = runtimeControl->captureControl.compare_exchange_strong(
        expected, desired, std::memory_order_acq_rel, std::memory_order_acquire);
    if (!armed)
    {
        runtimeControl->targetRangeActive.store(false, std::memory_order_release);
        lastArmWasTargetedRange.store(false, std::memory_order_release);
    }
    return armed;
}

std::optional<std::pair<std::int64_t, std::int64_t>>
MultiRegionCaptureManager::getArmedTargetRange() const noexcept
{
    const auto st = controlState(runtimeControl->captureControl.load(std::memory_order_acquire));
    if (st != CaptureState::WaitingForAudio && st != CaptureState::Capturing)
        return std::nullopt;
    if (!runtimeControl->targetRangeActive.load(std::memory_order_acquire))
        return std::nullopt;
    const auto s = runtimeControl->targetStartSample.load(std::memory_order_acquire);
    const auto e = runtimeControl->targetEndSample.load(std::memory_order_acquire);
    if (s < 0 || e <= s)
        return std::nullopt;
    return std::make_pair(s, e);
}

void MultiRegionCaptureManager::stopCapture()
{
    std::lock_guard<std::mutex> ctrlLock(controlMutex);
    transitionControlToIdleNextGen();
    runtimeControl->finalizeRequestGeneration.store(0, std::memory_order_release);
    runtimeControl->targetRangeActive.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(regionsMutex);
        drainFifoLocked(nullptr, /*discardAll=*/true, 0);
    }
}

void MultiRegionCaptureManager::writeToFifoAudioThread(AudioRuntimeControl& rt,
                                                       const juce::AudioBuffer<float>& input,
                                                       int srcOffset,
                                                       int numSamples,
                                                       std::int64_t hostStartSample,
                                                       std::uint64_t gen,
                                                       bool targeted) noexcept
{
    if (numSamples <= 0 || srcOffset < 0 || srcOffset + numSamples > input.getNumSamples())
        return;

    if (rt.sampleFifo.getFreeSpace() < numSamples ||
        rt.descFifo.getFreeSpace() < 1)
    {
        rt.droppedBlocks.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    int start1 = 0, size1 = 0, start2 = 0, size2 = 0;
    rt.sampleFifo.prepareToWrite(numSamples, start1, size1, start2, size2);
    if (size1 + size2 < numSamples)
    {
        rt.droppedBlocks.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    int dStart1 = 0, dSize1 = 0, dStart2 = 0, dSize2 = 0;
    rt.descFifo.prepareToWrite(1, dStart1, dSize1, dStart2, dSize2);
    if (dSize1 <= 0)
    {
        rt.droppedBlocks.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const int ringChannels = rt.sampleRing.getNumChannels();
    const int copyChannels = std::min(input.getNumChannels(), ringChannels);
    for (int ch = 0; ch < copyChannels; ++ch)
    {
        if (size1 > 0)
            rt.sampleRing.copyFrom(ch, start1, input, ch, srcOffset, size1);
        if (size2 > 0)
            rt.sampleRing.copyFrom(ch, start2, input, ch, srcOffset + size1, size2);
    }
    for (int ch = copyChannels; ch < ringChannels; ++ch)
    {
        if (size1 > 0)
            rt.sampleRing.clear(ch, start1, size1);
        if (size2 > 0)
            rt.sampleRing.clear(ch, start2, size2);
    }
    rt.sampleFifo.finishedWrite(size1 + size2);
    rt.descRing[static_cast<size_t>(dStart1)] =
        ChunkDesc{hostStartSample, numSamples, copyChannels, gen, targeted};
    rt.descFifo.finishedWrite(1);
}

void MultiRegionCaptureManager::processCaptureBlock(
    const juce::AudioBuffer<float>& input,
    bool hostIsPlaying,
    std::optional<std::int64_t> hostSamplePosition) noexcept
{
    auto* rt = runtimeControl.get();
    if (rt == nullptr)
        return;
    InFlightGuard captureGuard(rt->captureInFlight);
    if (rt->preparing.load(std::memory_order_seq_cst))
        return;
    const std::uint64_t ctrl = rt->captureControl.load(std::memory_order_seq_cst);
    const std::uint64_t gen = controlGen(ctrl);
    const bool targeted = controlTargeted(ctrl);
    CaptureState curState = controlState(ctrl);
    if (curState != CaptureState::WaitingForAudio && curState != CaptureState::Capturing)
        return;

    const bool rangeActive = rt->targetRangeActive.load(std::memory_order_acquire);
    const std::int64_t rangeStart = rt->targetStartSample.load(std::memory_order_acquire);
    const std::int64_t rangeEnd = rt->targetEndSample.load(std::memory_order_acquire);
    if (controlGen(rt->captureControl.load(std::memory_order_acquire)) != gen)
        return;

    if (gen != rt->audioObservedGeneration)
    {
        rt->audioObservedGeneration = gen;
        rt->audioExpectedHostPos.reset();
        rt->audioFallbackCursor = rangeActive ? rangeStart : 0;
    }

    if (!hostIsPlaying)
    {
        if (curState == CaptureState::Capturing &&
            rt->captureControl.load(std::memory_order_acquire) ==
                makeControl(gen, CaptureState::Capturing, targeted))
        {
            rt->finalizeRequestGeneration.store(gen, std::memory_order_release);
        }
        return;
    }

    const int numSamples = input.getNumSamples();
    if (numSamples <= 0)
        return;

    auto ensureCapturing = [&]() noexcept -> bool {
        if (curState == CaptureState::Capturing)
        {
            const auto liveCtrl = rt->captureControl.load(std::memory_order_acquire);
            return controlState(liveCtrl) == CaptureState::Capturing &&
                   controlGen(liveCtrl) == gen;
        }
        std::uint64_t expected = makeControl(gen, CaptureState::WaitingForAudio, targeted);
        const std::uint64_t desired = makeControl(gen, CaptureState::Capturing, targeted);
        if (!rt->captureControl.compare_exchange_strong(expected, desired,
                                                        std::memory_order_acq_rel,
                                                        std::memory_order_acquire))
        {
            if (expected != desired)
                return false;
        }
        curState = CaptureState::Capturing;
        return true;
    };

    if (rangeActive)
    {
        std::int64_t blockStart = 0;
        if (hostSamplePosition.has_value())
        {
            blockStart = *hostSamplePosition;
            if (rt->audioExpectedHostPos.has_value() &&
                withinSampleJitter(blockStart, *rt->audioExpectedHostPos))
            {
                blockStart = *rt->audioExpectedHostPos;
            }
        }
        else
        {
            blockStart = rt->audioFallbackCursor;
        }
        if (blockStart > std::numeric_limits<std::int64_t>::max() - numSamples)
            return;
        const std::int64_t blockEnd = blockStart + numSamples;
        rt->audioExpectedHostPos = blockEnd;
        rt->audioFallbackCursor = blockEnd;

        const std::int64_t clipStart = std::max<std::int64_t>({0, rangeStart, blockStart});
        const std::int64_t clipEnd = std::min(rangeEnd, blockEnd);
        if (clipEnd > clipStart)
        {
            if (!ensureCapturing())
                return;

            const int srcOffset = static_cast<int>(clipStart - blockStart);
            const int sliceLen = static_cast<int>(clipEnd - clipStart);
            const auto liveCtrl = rt->captureControl.load(std::memory_order_acquire);
            if (controlState(liveCtrl) != CaptureState::Capturing || controlGen(liveCtrl) != gen)
                return;
            writeToFifoAudioThread(*rt, input, srcOffset, sliceLen, clipStart, gen, targeted);
        }

        if (curState == CaptureState::Capturing && blockEnd >= rangeEnd &&
            rt->captureControl.load(std::memory_order_acquire) ==
                makeControl(gen, CaptureState::Capturing, targeted))
        {
            rt->finalizeRequestGeneration.store(gen, std::memory_order_release);
        }
        return;
    }

    // Unbounded multi-region capture: accept timeline jumps and non-contiguous items
    // cleanly without padding silence across gaps or halting capture.
    std::int64_t blockStart = 0;
    if (hostSamplePosition.has_value())
    {
        blockStart = *hostSamplePosition;
        if (rt->audioExpectedHostPos.has_value() &&
            withinSampleJitter(blockStart, *rt->audioExpectedHostPos))
        {
            blockStart = *rt->audioExpectedHostPos;
        }
    }
    else
    {
        blockStart = rt->audioFallbackCursor;
    }

    if (blockStart > std::numeric_limits<std::int64_t>::max() - numSamples)
        return;
    const std::int64_t blockEnd = blockStart + numSamples;
    rt->audioExpectedHostPos = blockEnd;
    rt->audioFallbackCursor = blockEnd;

    if (blockEnd <= 0)
        return;

    const std::int64_t clippedStart = std::max<std::int64_t>(0, blockStart);
    const int srcOffset = static_cast<int>(clippedStart - blockStart);
    const int sliceLen = static_cast<int>(blockEnd - clippedStart);
    if (sliceLen <= 0)
        return;

    if (!ensureCapturing())
        return;

    const auto liveCtrl = rt->captureControl.load(std::memory_order_acquire);
    if (controlState(liveCtrl) != CaptureState::Capturing || controlGen(liveCtrl) != gen)
        return;
    writeToFifoAudioThread(*rt, input, srcOffset, sliceLen, clippedStart, gen, targeted);
}

bool MultiRegionCaptureManager::finalizeCapture(bool* outWasTargetedRange,
                                                std::uint64_t expectedGeneration) noexcept
{
    std::uint64_t ctrl = runtimeControl->captureControl.load(std::memory_order_acquire);
    if (controlState(ctrl) != CaptureState::Capturing)
        return false;
    const std::uint64_t gen = controlGen(ctrl);
    if (expectedGeneration != 0 && gen != expectedGeneration)
        return false;
    const bool targeted = controlTargeted(ctrl);
    const std::uint64_t desired = makeControl(gen, CaptureState::Complete, targeted);
    if (!runtimeControl->captureControl.compare_exchange_strong(ctrl, desired,
                                                                std::memory_order_acq_rel,
                                                                std::memory_order_acquire))
    {
        return false;
    }
    std::uint64_t expectedReq = gen;
    runtimeControl->finalizeRequestGeneration.compare_exchange_strong(expectedReq, 0,
                                                                        std::memory_order_acq_rel,
                                                                        std::memory_order_acquire);
    runtimeControl->targetRangeActive.store(false, std::memory_order_release);
    if (outWasTargetedRange != nullptr)
        *outWasTargetedRange = targeted;
    return true;
}

bool MultiRegionCaptureManager::processPlaybackBlock(
    const juce::AudioBuffer<float>& input,
    juce::AudioBuffer<float>& output,
    const juce::AudioPlayHead::PositionInfo* posInfo) noexcept
{
    auto* rt = runtimeControl.get();
    if (rt == nullptr)
        return false;
    InFlightGuard guard(rt->playbackInFlight);
    if (rt->preparing.load(std::memory_order_seq_cst))
        return false;
    const auto* snap = rt->activePlaybackPtr.load(std::memory_order_seq_cst);
    if (snap == nullptr || snap->slices.empty() || !isValidSampleRate(snap->sampleRate))
    {
        rt->playbackReadPositionValid = false;
        return false;
    }

    const int numSamples = output.getNumSamples();
    const int numChannels = output.getNumChannels();
    if (numSamples <= 0 || numChannels <= 0 || input.getNumSamples() < numSamples)
        return false;

    std::int64_t hostPos = 0;
    bool haveHostPos = false;
    if (posInfo != nullptr)
    {
        if (auto time = posInfo->getTimeInSamples())
        {
            hostPos = *time;
            haveHostPos = true;
        }
        else if (auto seconds = posInfo->getTimeInSeconds())
        {
            if (auto safePos = secondsToSamplesSafe(*seconds, snap->sampleRate))
            {
                hostPos = *safePos;
                haveHostPos = true;
            }
        }
    }

    const bool hostPlaying = posInfo != nullptr && posInfo->getIsPlaying();
    std::int64_t posSamples = 0;
    if (!hostPlaying)
    {
        posSamples = haveHostPos ? hostPos
                                 : (rt->playbackReadPositionValid
                                        ? rt->playbackReadPosition
                                        : 0);
        rt->playbackReadPositionValid = false;
    }
    else
    {
        if (!haveHostPos)
            posSamples = rt->playbackReadPositionValid
                             ? rt->playbackReadPosition
                             : 0;
        else if (!rt->playbackReadPositionValid ||
                 !withinSampleJitter(hostPos, rt->playbackReadPosition))
            posSamples = hostPos;
        else
            posSamples = rt->playbackReadPosition;
        if (posSamples > std::numeric_limits<std::int64_t>::max() - numSamples)
        {
            rt->playbackReadPositionValid = false;
            return false;
        }
        rt->playbackReadPosition = posSamples + numSamples;
        rt->playbackReadPositionValid = true;
    }

    if (posSamples > std::numeric_limits<std::int64_t>::max() - numSamples)
    {
        rt->playbackReadPositionValid = false;
        return false;
    }
    const std::int64_t blockStart = posSamples;
    const std::int64_t blockEnd = posSamples + numSamples;
    if (blockEnd <= 0)
    {
        rt->playbackReadPositionValid = false;
        return false;
    }

    // Locate first slice whose endSample > blockStart.
    auto it = std::lower_bound(
        snap->slices.begin(), snap->slices.end(), blockStart,
        [](const PlaybackSlice& slice, std::int64_t target) {
            return slice.endSample <= target;
        });
    if (it == snap->slices.end() || it->startSample >= blockEnd)
        return false;

    // Start with dry input so gaps and non-covered portions of a straddling block pass through untouched.
    if (&input != &output)
    {
        const int inChannels = std::min(numChannels, input.getNumChannels());
        for (int ch = 0; ch < inChannels; ++ch)
            output.copyFrom(ch, 0, input, ch, 0, numSamples);
        for (int ch = inChannels; ch < numChannels; ++ch)
            output.clear(ch, 0, numSamples);
    }

    bool playedAny = false;
    for (; it != snap->slices.end() && it->startSample < blockEnd; ++it)
    {
        const std::int64_t ovStart = std::max(blockStart, it->startSample);
        const std::int64_t ovEnd = std::min(blockEnd, it->endSample);
        const std::int64_t ovLen = ovEnd - ovStart;
        if (ovLen <= 0 || it->audio.getNumSamples() <= 0 || it->audio.getNumChannels() <= 0)
            continue;

        const std::int64_t sliceLen = it->endSample - it->startSample;
        const bool useEdgeFade = sliceLen >= kMinSamplesForEdgeFade;
        const int sliceChannels = it->audio.getNumChannels();

        for (std::int64_t s = ovStart; s < ovEnd; ++s)
        {
            const int dstIdx = static_cast<int>(s - blockStart);
            const std::int64_t srcOffset = s - it->startSample;
            if (srcOffset < 0 || srcOffset >= it->audio.getNumSamples())
                continue;
            const int srcIdx = static_cast<int>(srcOffset);

            float gain = 1.0f;
            if (useEdgeFade)
            {
                if (srcOffset < kEdgeFadeSamples)
                    gain = static_cast<float>(srcOffset + 1) / static_cast<float>(kEdgeFadeSamples);
                else if (sliceLen - 1 - srcOffset < kEdgeFadeSamples)
                    gain = static_cast<float>(sliceLen - srcOffset) / static_cast<float>(kEdgeFadeSamples);
            }

            for (int ch = 0; ch < numChannels; ++ch)
            {
                const int srcCh = std::min(ch, sliceChannels - 1);
                const float wet = it->audio.getSample(srcCh, srcIdx);
                const float dry = output.getSample(ch, dstIdx);
                output.setSample(ch, dstIdx, dry + gain * (wet - dry));
            }
        }
        playedAny = true;
    }

    return playedAny;
}

void MultiRegionCaptureManager::drainFifoLocked(std::vector<DrainedChunk>* outChunks,
                                                bool discardAll,
                                                std::uint64_t expectedGen)
{
    while (runtimeControl->descFifo.getNumReady() > 0)
    {
        int dStart1 = 0, dSize1 = 0, dStart2 = 0, dSize2 = 0;
        runtimeControl->descFifo.prepareToRead(1, dStart1, dSize1, dStart2, dSize2);
        if (dSize1 <= 0)
            break;

        const ChunkDesc desc = runtimeControl->descRing[static_cast<size_t>(dStart1)];
        runtimeControl->descFifo.finishedRead(1);

        if (desc.numSamples <= 0)
            continue;

        int sStart1 = 0, sSize1 = 0, sStart2 = 0, sSize2 = 0;
        runtimeControl->sampleFifo.prepareToRead(desc.numSamples, sStart1, sSize1, sStart2, sSize2);
        const int readTotal = sSize1 + sSize2;
        if (readTotal <= 0)
            continue;

        const bool keep = !discardAll && desc.generation == expectedGen;
        if (keep)
        {
            const int chCount = juce::jlimit(
                1, runtimeControl->sampleRing.getNumChannels(),
                desc.numChannels > 0 ? desc.numChannels : runtimeControl->sampleRing.getNumChannels());
            juce::AudioBuffer<float> chunk(chCount, readTotal);
            for (int ch = 0; ch < chCount; ++ch)
            {
                if (sSize1 > 0)
                    chunk.copyFrom(ch, 0, runtimeControl->sampleRing, ch, sStart1, sSize1);
                if (sSize2 > 0)
                    chunk.copyFrom(ch, sSize1, runtimeControl->sampleRing, ch, sStart2, sSize2);
            }
            runtimeControl->sampleFifo.finishedRead(readTotal);

            if (ingestSamplesLocked(desc.hostStartSample, chunk, captureSampleRate,
                                    /*markDirty=*/true, /*allowShortDrop=*/!desc.targeted) &&
                outChunks != nullptr)
            {
                outChunks->push_back(DrainedChunk{desc.hostStartSample, std::move(chunk), captureSampleRate});
            }
        }
        else
        {
            runtimeControl->sampleFifo.finishedRead(readTotal);
        }
    }
}

int MultiRegionCaptureManager::drainCapturedChunks(std::vector<DrainedChunk>* outChunks,
                                                   bool* outDrainedFinalized,
                                                   bool* outFinalizedTargeted)
{
    if (outDrainedFinalized != nullptr)
        *outDrainedFinalized = false;
    if (outFinalizedTargeted != nullptr)
        *outFinalizedTargeted = false;
    std::lock_guard<std::mutex> ctrlLock(controlMutex);
    int result = 0;
    const auto snapCtrl = runtimeControl->captureControl.load(std::memory_order_seq_cst);
    const bool wasComplete = controlState(snapCtrl) == CaptureState::Complete;
    const auto snapGen = controlGen(snapCtrl);
    if (wasComplete)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
        while (runtimeControl->captureInFlight.load(std::memory_order_seq_cst) > 0 &&
               std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::yield();
        }
    }
    {
        std::lock_guard<std::mutex> lock(regionsMutex);
        const size_t before = outChunks != nullptr ? outChunks->size() : 0;
        const auto prevRev = contentRevision.load(std::memory_order_relaxed);
        drainFifoLocked(outChunks, /*discardAll=*/false, snapGen);
        if (outChunks != nullptr)
            result = static_cast<int>(outChunks->size() - before);
        else
            result = contentRevision.load(std::memory_order_relaxed) != prevRev ? 1 : 0;
    }
    if (wasComplete)
    {
        std::uint64_t expected = snapCtrl;
        if (runtimeControl->captureControl.compare_exchange_strong(
                expected, makeControl(snapGen + 1, CaptureState::Idle, false),
                std::memory_order_acq_rel, std::memory_order_acquire))
        {
            if (outDrainedFinalized != nullptr)
                *outDrainedFinalized = true;
            if (outFinalizedTargeted != nullptr)
                *outFinalizedTargeted = controlTargeted(snapCtrl);
        }
    }
    reclaimRetiredSnapshots();
    return result;
}

std::int64_t MultiRegionCaptureManager::computeTotalSamplesLocked() const noexcept
{
    std::int64_t total = 0;
    for (const auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        total += r.validSamples;
    }
    return total;
}

bool MultiRegionCaptureManager::ingestSamplesLocked(std::int64_t hostStartSample,
                                                    const juce::AudioBuffer<float>& audio,
                                                    double sampleRate,
                                                    bool markDirty,
                                                    bool allowShortDrop)
{
    if (hostStartSample < 0 || audio.getNumSamples() <= 0 ||
        audio.getNumChannels() <= 0 || audio.getNumChannels() > kMaxChannels ||
        !isValidSampleRate(sampleRate))
    {
        return false;
    }

    const std::int64_t maxTimeline = maxTimelineSamplesForRate(sampleRate);
    if (maxTimeline > 0 && hostStartSample >= maxTimeline)
    {
        runtimeControl->droppedBlocks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    juce::AudioBuffer<float> working;
    const juce::AudioBuffer<float>* src = &audio;
    if (isValidSampleRate(captureSampleRate) && !juce::approximatelyEqual(sampleRate, captureSampleRate))
    {
        const double estOutD = static_cast<double>(audio.getNumSamples()) *
                               captureSampleRate / sampleRate;
        const std::int64_t maxTotalPre = maxTotalCapturedSamples.load(std::memory_order_acquire);
        if (!std::isfinite(estOutD) || estOutD <= 0.0 ||
            estOutD > static_cast<double>(kMaxBufferSamples) ||
            (maxTotalPre > 0 && estOutD > static_cast<double>(maxTotalPre) + 2.0))
        {
            runtimeControl->droppedBlocks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        const double startSec = static_cast<double>(hostStartSample) / sampleRate;
        working = AudioResampler::resample(audio, sampleRate, captureSampleRate);
        hostStartSample = std::max<std::int64_t>(
            0, static_cast<std::int64_t>(std::llround(startSec * captureSampleRate)));
        src = &working;
    }
    if (src->getNumSamples() <= 0)
        return false;

    const double effectiveRate = isValidSampleRate(captureSampleRate) ? captureSampleRate : sampleRate;
    const std::int64_t effectiveMaxTimeline = maxTimelineSamplesForRate(effectiveRate);
    if (effectiveMaxTimeline > 0 && hostStartSample >= effectiveMaxTimeline)
    {
        runtimeControl->droppedBlocks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    const std::int64_t maxTotal = maxTotalCapturedSamples.load(std::memory_order_acquire);
    const std::int64_t newStart = hostStartSample;
    std::int64_t newLen = src->getNumSamples();
    if (effectiveMaxTimeline > 0 && newStart + newLen > effectiveMaxTimeline)
        newLen = effectiveMaxTimeline - newStart;
    if (newLen <= 0 || newLen > kMaxBufferSamples)
    {
        runtimeControl->droppedBlocks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const std::int64_t newEnd = newStart + newLen;

    // Gather all existing regions that overlap or touch [newStart, newEnd].
    std::vector<std::int64_t> overlappingKeys;
    std::int64_t overlappedOldSamples = 0;
    for (auto it = regions.begin(); it != regions.end(); ++it)
    {
        const auto& r = it->second;
        if (r.startSample <= newEnd && r.endSample() >= newStart)
        {
            overlappingKeys.push_back(it->first);
            const std::int64_t ovS = std::max(r.startSample, newStart);
            const std::int64_t ovE = std::min(r.endSample(), newEnd);
            if (ovE > ovS)
                overlappedOldSamples += (ovE - ovS);
        }
        else if (r.startSample > newEnd)
        {
            break;
        }
    }

    const std::int64_t addedSamples = newLen - overlappedOldSamples;
    if (maxTotal > 0 && computeTotalSamplesLocked() + addedSamples > maxTotal)
    {
        runtimeControl->droppedBlocks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    // Fast path: exact contiguous append to a single existing region.
    if (overlappingKeys.size() == 1)
    {
        auto it = regions.find(overlappingKeys[0]);
        if (it != regions.end() && it->second.endSample() == newStart)
        {
            auto& existing = it->second;
            const std::int64_t prevValid = existing.validSamples;
            if (newLen > kMaxBufferSamples - prevValid)
            {
                runtimeControl->droppedBlocks.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            const std::int64_t nextLen = prevValid + newLen;
            const std::int64_t budgetCap =
                maxTotalCapturedSamples.load(std::memory_order_acquire);
            ensureBufferCapacity(existing.rawAudio, src->getNumChannels(),
                                 prevValid, nextLen, budgetCap);
            for (int ch = 0; ch < existing.rawAudio.getNumChannels(); ++ch)
            {
                const int srcCh = std::min(ch, src->getNumChannels() - 1);
                existing.rawAudio.copyFrom(ch, static_cast<int>(prevValid),
                                           *src, srcCh, 0, static_cast<int>(newLen));
            }
            existing.validSamples = nextLen;
            if (existing.hasProcessedAudio())
            {
                ensureBufferCapacity(
                    existing.processedAudio, src->getNumChannels(),
                    std::min<std::int64_t>(existing.processedAudio.getNumSamples(), prevValid),
                    nextLen, budgetCap);
                for (int ch = 0; ch < existing.processedAudio.getNumChannels(); ++ch)
                {
                    const int srcCh = std::min(ch, src->getNumChannels() - 1);
                    existing.processedAudio.copyFrom(ch, static_cast<int>(prevValid),
                                                     *src, srcCh, 0, static_cast<int>(newLen));
                }
            }
            if (markDirty)
                existing.dirty = true;
            existing.allowShortDrop = existing.allowShortDrop && allowShortDrop;
            existing.generation = allocateGenerationLocked();
            updateAtomicMetricsLocked();
            snapshotEpoch.fetch_add(1, std::memory_order_acq_rel);
            contentRevision.fetch_add(1, std::memory_order_release);
            return true;
        }
    }

    // Disjoint new region: allocate only this region's samples (zero gap silence).
    if (overlappingKeys.empty())
    {
        if (regions.size() >= static_cast<size_t>(kMaxSerializedRegions))
        {
            runtimeControl->droppedBlocks.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        CaptureRegion region;
        region.startSample = newStart;
        region.sampleRate = effectiveRate;
        const std::int64_t budgetCap =
            maxTotalCapturedSamples.load(std::memory_order_acquire);
        ensureBufferCapacity(region.rawAudio, src->getNumChannels(), 0, newLen,
                             budgetCap);
        for (int ch = 0; ch < src->getNumChannels(); ++ch)
            region.rawAudio.copyFrom(ch, 0, *src, ch, 0, static_cast<int>(newLen));
        region.validSamples = newLen;
        region.dirty = markDirty;
        region.allowShortDrop = allowShortDrop;
        region.generation = allocateGenerationLocked();
        regions[newStart] = std::move(region);
        updateAtomicMetricsLocked();
        snapshotEpoch.fetch_add(1, std::memory_order_acq_rel);
        contentRevision.fetch_add(1, std::memory_order_release);
        return true;
    }

    // Overlap / punch-in / bridge merge path: coalesce overlapping regions, preserving
    // untouched prefix/suffix raw and processed audio while overwriting [newStart, newEnd).
    std::int64_t mergedStart = newStart;
    std::int64_t mergedEnd = newEnd;
    int mergedChannels = src->getNumChannels();
    bool anyHasProcessed = false;
    bool anyWasDirty = markDirty;
    bool allAllowShortDrop = allowShortDrop;
    for (const auto key : overlappingKeys)
    {
        const auto& r = regions[key];
        mergedStart = std::min(mergedStart, r.startSample);
        mergedEnd = std::max(mergedEnd, r.endSample());
        mergedChannels = std::max(mergedChannels, r.rawAudio.getNumChannels());
        if (r.hasProcessedAudio())
        {
            anyHasProcessed = true;
            mergedChannels = std::max(mergedChannels, r.processedAudio.getNumChannels());
        }
        anyWasDirty = anyWasDirty || r.dirty;
        allAllowShortDrop = allAllowShortDrop && r.allowShortDrop;
    }

    const std::int64_t mergedLen = mergedEnd - mergedStart;
    if (mergedLen <= 0 || mergedLen > kMaxBufferSamples)
    {
        runtimeControl->droppedBlocks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    CaptureRegion merged;
    merged.startSample = mergedStart;
    merged.sampleRate = effectiveRate;
    merged.rawAudio.setSize(mergedChannels, static_cast<int>(mergedLen));
    merged.rawAudio.clear();
    merged.validSamples = mergedLen;

    if (anyHasProcessed)
    {
        merged.processedAudio.setSize(mergedChannels, static_cast<int>(mergedLen));
        merged.processedAudio.clear();
    }

    for (const auto key : overlappingKeys)
    {
        const auto& r = regions[key];
        const int dstOffset = static_cast<int>(r.startSample - mergedStart);
        const int copyLen = static_cast<int>(std::min<std::int64_t>(r.validSamples, r.rawAudio.getNumSamples()));
        if (copyLen > 0)
        {
            for (int ch = 0; ch < mergedChannels; ++ch)
            {
                const int srcCh = std::min(ch, r.rawAudio.getNumChannels() - 1);
                merged.rawAudio.copyFrom(ch, dstOffset, r.rawAudio, srcCh, 0, copyLen);
            }
        }
        if (anyHasProcessed)
        {
            const auto& pSrc = r.hasProcessedAudio() ? r.processedAudio : r.rawAudio;
            const int pLen = static_cast<int>(std::min<std::int64_t>(r.validSamples, pSrc.getNumSamples()));
            if (pLen > 0)
            {
                for (int ch = 0; ch < mergedChannels; ++ch)
                {
                    const int srcCh = std::min(ch, pSrc.getNumChannels() - 1);
                    merged.processedAudio.copyFrom(ch, dstOffset, pSrc, srcCh, 0, pLen);
                }
            }
        }
    }

    // Overwrite [newStart, newEnd) with the new capture samples.
    const int punchOffset = static_cast<int>(newStart - mergedStart);
    for (int ch = 0; ch < mergedChannels; ++ch)
    {
        const int srcCh = std::min(ch, src->getNumChannels() - 1);
        merged.rawAudio.copyFrom(ch, punchOffset, *src, srcCh, 0, static_cast<int>(newLen));
        if (anyHasProcessed)
            merged.processedAudio.copyFrom(ch, punchOffset, *src, srcCh, 0, static_cast<int>(newLen));
    }

    for (const auto key : overlappingKeys)
        regions.erase(key);

    merged.dirty = anyWasDirty;
    merged.allowShortDrop = allAllowShortDrop;
    merged.generation = allocateGenerationLocked();
    regions[mergedStart] = std::move(merged);
    updateAtomicMetricsLocked();
    snapshotEpoch.fetch_add(1, std::memory_order_acq_rel);
    contentRevision.fetch_add(1, std::memory_order_release);
    return true;
}

bool MultiRegionCaptureManager::ingestRegionAudio(std::int64_t startSample,
                                                  const juce::AudioBuffer<float>& audio,
                                                  double sampleRate,
                                                  bool markDirty)
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    return ingestSamplesLocked(startSample, audio, sampleRate, markDirty);
}

std::vector<DirtyRegionWorkItem> MultiRegionCaptureManager::getDirtyRegions(double minSecondsToKeep)
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    std::vector<DirtyRegionWorkItem> out;
    bool erasedAny = false;
    for (auto it = regions.begin(); it != regions.end();)
    {
        auto& r = it->second;
        if (!r.dirty)
        {
            ++it;
            continue;
        }
        const std::int64_t minSamples =
            minSecondsToKeep > 0.0
                ? static_cast<std::int64_t>(std::llround(minSecondsToKeep * r.sampleRate))
                : 0;
        if (r.allowShortDrop && r.validSamples < minSamples && !r.hasProcessedAudio())
        {
            it = regions.erase(it);
            erasedAny = true;
            contentRevision.fetch_add(1, std::memory_order_release);
            continue;
        }
        auto rawCopy = sliceExactBuffer(r.rawAudio, 0, r.validSamples);
        if (rawCopy.getNumSamples() > 0)
        {
            out.push_back(DirtyRegionWorkItem{
                r.startSample, r.endSample(), r.sampleRate, r.generation, std::move(rawCopy)});
        }
        ++it;
    }
    if (erasedAny)
    {
        snapshotEpoch.fetch_add(1, std::memory_order_acq_rel);
        updateAtomicMetricsLocked();
    }
    return out;
}

bool MultiRegionCaptureManager::markRegionClean(std::int64_t startSample,
                                                std::uint64_t expectedGeneration)
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    const auto it = regions.find(startSample);
    if (it == regions.end() || it->second.generation != expectedGeneration)
        return false;
    it->second.dirty = false;
    it->second.allowShortDrop = false;
    contentRevision.fetch_add(1, std::memory_order_release);
    return true;
}

bool MultiRegionCaptureManager::isRegionCurrentAndDirty(std::int64_t startSample,
                                                        std::uint64_t expectedGeneration) const
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    const auto it = regions.find(startSample);
    return it != regions.end() && it->second.generation == expectedGeneration && it->second.dirty;
}

int MultiRegionCaptureManager::markRangeDirty(std::int64_t startSample, std::int64_t endSample)
{
    if (startSample < 0 || endSample <= startSample)
        return 0;
    std::lock_guard<std::mutex> lock(regionsMutex);
    int marked = 0;
    for (auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        if (r.startSample < endSample && r.endSample() > startSample)
        {
            r.dirty = true;
            r.allowShortDrop = false;
            r.generation = allocateGenerationLocked();
            ++marked;
        }
    }
    if (marked > 0)
        contentRevision.fetch_add(1, std::memory_order_release);
    return marked;
}

bool MultiRegionCaptureManager::hasRegionIntersecting(std::int64_t startSample,
                                                      std::int64_t endSample) const
{
    if (startSample < 0 || endSample <= startSample)
        return false;
    std::lock_guard<std::mutex> lock(regionsMutex);
    for (const auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        if (r.startSample < endSample && r.endSample() > startSample)
            return true;
        if (r.startSample >= endSample)
            break;
    }
    return false;
}

bool MultiRegionCaptureManager::setRegionProcessedAudio(std::int64_t startSample,
                                                        const juce::AudioBuffer<float>& processed,
                                                        double processedRate)
{
    if (processed.getNumSamples() <= 0 || processed.getNumChannels() <= 0 ||
        processed.getNumChannels() > kMaxChannels || !isValidSampleRate(processedRate))
    {
        return false;
    }
    std::lock_guard<std::mutex> lock(regionsMutex);
    auto it = regions.find(startSample);
    if (it == regions.end() || it->second.validSamples <= 0)
        return false;
    auto& r = it->second;
    if (juce::approximatelyEqual(processedRate, r.sampleRate) &&
        processed.getNumSamples() == static_cast<int>(r.validSamples))
    {
        r.processedAudio.makeCopyOf(processed);
    }
    else
    {
        r.processedAudio = AudioResampler::resample(
            processed, processedRate, r.sampleRate, static_cast<int>(r.validSamples));
    }
    snapshotEpoch.fetch_add(1, std::memory_order_acq_rel);
    contentRevision.fetch_add(1, std::memory_order_release);
    return true;
}

void MultiRegionCaptureManager::syncProcessedAudioFromProject(const Project& project)
{
    const auto& audio = project.getAudioData();
    const auto& waveform = project.getPlaybackBuffer();
    const double projRate = static_cast<double>(audio.sampleRate);
    if (waveform.getNumSamples() <= 0 || waveform.getNumChannels() <= 0 ||
        waveform.getNumChannels() > kMaxChannels || !isValidSampleRate(projRate))
        return;

    const std::int64_t projSamples = waveform.getNumSamples();

    std::lock_guard<std::mutex> lock(regionsMutex);
    bool anyUpdated = false;
    for (auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        if (r.dirty || r.validSamples <= 0 || !isValidSampleRate(r.sampleRate))
            continue;
        const std::int64_t pStart =
            static_cast<std::int64_t>(std::llround(r.startSeconds() * projRate));
        std::int64_t pEnd =
            static_cast<std::int64_t>(std::llround(r.endSeconds() * projRate));
        if (pEnd == projSamples + 1 && pEnd - pStart > 1)
            pEnd = projSamples;
        if (pStart < 0 || pEnd <= pStart || pEnd > projSamples)
            continue;
        const auto slice = sliceExactBuffer(waveform, pStart, pEnd - pStart);
        if (slice.getNumSamples() <= 0)
            continue;
        juce::AudioBuffer<float> nextProc;
        if (juce::approximatelyEqual(projRate, r.sampleRate) &&
            slice.getNumSamples() == static_cast<int>(r.validSamples))
        {
            nextProc.makeCopyOf(slice);
        }
        else
        {
            nextProc = AudioResampler::resample(
                slice, projRate, r.sampleRate, static_cast<int>(r.validSamples));
        }
        bool identical =
            r.processedAudio.getNumChannels() == nextProc.getNumChannels() &&
            r.processedAudio.getNumSamples() == nextProc.getNumSamples();
        if (identical && nextProc.getNumSamples() > 0)
        {
            const size_t planeBytes = static_cast<size_t>(nextProc.getNumSamples()) * sizeof(float);
            for (int ch = 0; ch < nextProc.getNumChannels(); ++ch)
            {
                if (std::memcmp(r.processedAudio.getReadPointer(ch),
                                nextProc.getReadPointer(ch), planeBytes) != 0)
                {
                    identical = false;
                    break;
                }
            }
        }
        if (identical)
            continue;
        r.processedAudio = std::move(nextProc);
        anyUpdated = true;
    }
    if (anyUpdated)
    {
        snapshotEpoch.fetch_add(1, std::memory_order_acq_rel);
        contentRevision.fetch_add(1, std::memory_order_release);
    }
}

void MultiRegionCaptureManager::publishPlaybackSnapshot(double hostSampleRate)
{
    if (!isValidSampleRate(hostSampleRate))
        return;

    std::shared_ptr<SparsePlaybackTimeline> next;
    std::uint64_t snapEpoch = 0;
    {
        std::lock_guard<std::mutex> lock(regionsMutex);
        snapEpoch = snapshotEpoch.load(std::memory_order_acquire);
        if (!regions.empty())
        {
            next = std::make_shared<SparsePlaybackTimeline>();
            next->sampleRate = hostSampleRate;
            next->slices.reserve(regions.size());
            std::int64_t prevEnd = 0;
            for (const auto& [key, r] : regions)
            {
                juce::ignoreUnused(key);
                if (r.validSamples <= 0 || !isValidSampleRate(r.sampleRate))
                    continue;
                const auto src = r.hasProcessedAudio()
                                     ? sliceExactBuffer(r.processedAudio, 0,
                                                        std::min<std::int64_t>(r.validSamples,
                                                                               r.processedAudio.getNumSamples()))
                                     : sliceExactBuffer(r.rawAudio, 0, r.validSamples);
                if (src.getNumSamples() <= 0)
                    continue;

                if (juce::approximatelyEqual(r.sampleRate, hostSampleRate))
                {
                    const std::int64_t rawS0 = std::max<std::int64_t>(0, r.startSample);
                    const std::int64_t s0 = std::max(prevEnd, rawS0);
                    const std::int64_t s1 = rawS0 + src.getNumSamples();
                    if (s1 <= s0)
                        continue;
                    juce::AudioBuffer<float> hostBuf =
                        s0 > rawS0 ? sliceExactBuffer(src, s0 - rawS0, s1 - s0) : src;
                    if (hostBuf.getNumSamples() <= 0)
                        continue;
                    prevEnd = s0 + hostBuf.getNumSamples();
                    next->slices.push_back(PlaybackSlice{s0, prevEnd, std::move(hostBuf)});
                }
                else
                {
                    const auto span = computeMonotonicResampledSpan(
                        r.startSeconds(), r.endSeconds(), hostSampleRate, prevEnd);
                    if (span.numSamples <= 0 || span.numSamples > kMaxBufferSamples)
                        continue;
                    juce::AudioBuffer<float> hostBuf = AudioResampler::resample(
                        src, r.sampleRate, hostSampleRate, static_cast<int>(span.numSamples));
                    if (hostBuf.getNumSamples() <= 0)
                        continue;
                    const std::int64_t s0 = span.startSample;
                    const std::int64_t s1 = s0 + hostBuf.getNumSamples();
                    prevEnd = s1;
                    next->slices.push_back(PlaybackSlice{s0, s1, std::move(hostBuf)});
                }
            }
            if (next->slices.empty())
                next.reset();
        }
    }

    std::lock_guard<std::mutex> pubLock(publishMutex);
    if (runtimeControl->preparing.load(std::memory_order_seq_cst))
        return;
    if (snapEpoch < publishedSnapshotEpoch ||
        snapEpoch != snapshotEpoch.load(std::memory_order_acquire))
    {
        return;
    }
    publishedSnapshotEpoch = snapEpoch;
    if (currentSnapshot)
        retiredSnapshots.push_back(std::move(currentSnapshot));
    currentSnapshot = std::move(next);
    runtimeControl->activePlaybackPtr.store(currentSnapshot.get(), std::memory_order_seq_cst);
    if (runtimeControl->playbackInFlight.load(std::memory_order_seq_cst) == 0)
        retiredSnapshots.clear();
    retiredSnapshotCount.store(retiredSnapshots.size(), std::memory_order_release);
}

void MultiRegionCaptureManager::reclaimRetiredSnapshots()
{
    sweepLeakedRuntimes();
    std::lock_guard<std::mutex> pubLock(publishMutex);
    if (runtimeControl->playbackInFlight.load(std::memory_order_seq_cst) == 0)
        retiredSnapshots.clear();
    retiredSnapshotCount.store(retiredSnapshots.size(), std::memory_order_release);
}

std::vector<RegionSnapshot> MultiRegionCaptureManager::getRegionSnapshots() const
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    std::vector<RegionSnapshot> out;
    out.reserve(regions.size());
    for (const auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        out.push_back(RegionSnapshot{
            r.startSample,
            r.endSample(),
            r.startSeconds(),
            r.endSeconds(),
            r.sampleRate,
            r.dirty,
            r.hasProcessedAudio(),
            r.generation
        });
    }
    return out;
}

size_t MultiRegionCaptureManager::getRegionCount() const
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    return regions.size();
}

std::vector<std::pair<double, double>> MultiRegionCaptureManager::getPlaybackRegionRangesSeconds() const
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    std::vector<std::pair<double, double>> ranges;
    ranges.reserve(regions.size());
    for (const auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        if (r.validSamples > 0 && r.sampleRate > 0.0)
            ranges.emplace_back(r.startSeconds(), r.endSeconds());
    }
    return ranges;
}

std::int64_t MultiRegionCaptureManager::getTotalCapturedSamples() const
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    return computeTotalSamplesLocked();
}

void MultiRegionCaptureManager::clearAllRegions()
{
    std::lock_guard<std::mutex> ctrlLock(controlMutex);
    transitionControlToIdleNextGen();
    runtimeControl->finalizeRequestGeneration.store(0, std::memory_order_release);
    runtimeControl->targetRangeActive.store(false, std::memory_order_release);
    std::uint64_t nextEpoch = 0;
    {
        std::lock_guard<std::mutex> lock(regionsMutex);
        drainFifoLocked(nullptr, /*discardAll=*/true, 0);
        regions.clear();
        nextEpoch = snapshotEpoch.fetch_add(1, std::memory_order_acq_rel) + 1;
        updateAtomicMetricsLocked();
        contentRevision.fetch_add(1, std::memory_order_release);
    }
    std::lock_guard<std::mutex> pubLock(publishMutex);
    if (publishedSnapshotEpoch <= nextEpoch)
    {
        publishedSnapshotEpoch = nextEpoch;
        if (currentSnapshot)
            retiredSnapshots.push_back(std::move(currentSnapshot));
        runtimeControl->activePlaybackPtr.store(nullptr, std::memory_order_seq_cst);
        if (runtimeControl->playbackInFlight.load(std::memory_order_seq_cst) == 0)
            retiredSnapshots.clear();
        retiredSnapshotCount.store(retiredSnapshots.size(), std::memory_order_release);
    }
}

bool MultiRegionCaptureManager::serializeRegions(juce::OutputStream& out) const
{
    std::lock_guard<std::mutex> lock(regionsMutex);
    if (regions.size() > static_cast<size_t>(kMaxSerializedRegions))
        return false;

    if (!out.writeInt(static_cast<int>(kMultiRegionCaptureMagic)) ||
        !out.writeInt(kMultiRegionCaptureVersion) ||
        !out.writeInt(static_cast<int>(regions.size())))
    {
        return false;
    }

    for (const auto& [key, r] : regions)
    {
        juce::ignoreUnused(key);
        if (r.validSamples <= 0 || r.validSamples > kMaxBufferSamples ||
            !isValidSampleRate(r.sampleRate) ||
            r.generation < 1 || r.generation > kMaxSafeGeneration)
            return false;

        const int rawCh = r.rawAudio.getNumChannels();
        if (rawCh < 1 || rawCh > kMaxChannels)
            return false;
        const int numSamples = static_cast<int>(r.validSamples);
        if (r.rawAudio.getNumSamples() < numSamples)
            return false;
        const bool hasProc = r.hasProcessedAudio() &&
                             r.processedAudio.getNumSamples() >= numSamples;
        const int procCh = hasProc ? r.processedAudio.getNumChannels() : 0;
        if (hasProc && (procCh < 1 || procCh > kMaxChannels))
            return false;

        if (!out.writeInt64(r.startSample) ||
            !out.writeDouble(r.sampleRate) ||
            !out.writeInt(rawCh) ||
            !out.writeInt(numSamples) ||
            !out.writeBool(r.dirty) ||
            !out.writeInt64(static_cast<juce::int64>(r.generation)) ||
            !out.writeBool(hasProc) ||
            !out.writeInt(procCh))
        {
            return false;
        }

        const size_t planeBytes = static_cast<size_t>(numSamples) * sizeof(float);
        for (int ch = 0; ch < rawCh; ++ch)
            if (!out.write(r.rawAudio.getReadPointer(ch), planeBytes))
                return false;

        if (hasProc)
        {
            for (int ch = 0; ch < procCh; ++ch)
                if (!out.write(r.processedAudio.getReadPointer(ch), planeBytes))
                    return false;
        }
    }
    return true;
}

bool MultiRegionCaptureManager::deserializeRegions(juce::InputStream& in)
{
    if (in.getNumBytesRemaining() < 12)
        return false;
    if (static_cast<std::uint32_t>(in.readInt()) != kMultiRegionCaptureMagic)
        return false;
    if (in.readInt() != kMultiRegionCaptureVersion)
        return false;

    const int count = in.readInt();
    if (count < 0 || count > static_cast<int>(kMaxSerializedRegions))
        return false;

    const int maxSeconds = maxCaptureSecondsConfig.load(std::memory_order_acquire);
    double streamSampleRate = 0.0;
    std::int64_t streamMaxTotal = 0;
    std::int64_t runningTotal = 0;
    std::int64_t prevEnd = -1;
    std::uint64_t maxGen = 0;
    std::map<std::int64_t, CaptureRegion> parsed;

    for (int i = 0; i < count; ++i)
    {
        if (in.getNumBytesRemaining() < 38)
            return false;

        const std::int64_t startSample = in.readInt64();
        const double sampleRate = in.readDouble();
        const int rawCh = in.readInt();
        const int numSamples = in.readInt();
        const bool dirty = in.readBool();
        const auto genRaw = in.readInt64();
        const bool hasProc = in.readBool();
        const int procCh = in.readInt();

        if (startSample < 0 || !isValidSampleRate(sampleRate) ||
            rawCh < 1 || rawCh > kMaxChannels ||
            numSamples < 1 || numSamples > static_cast<int>(kMaxBufferSamples) ||
            genRaw < 1 || static_cast<std::uint64_t>(genRaw) > kMaxSafeGeneration ||
            (hasProc && (procCh < 1 || procCh > kMaxChannels)) ||
            (!hasProc && procCh != 0))
        {
            return false;
        }

        if (i == 0)
        {
            streamSampleRate = sampleRate;
            streamMaxTotal = computeBudgetSamples(streamSampleRate, maxSeconds);
        }
        else if (!juce::approximatelyEqual(sampleRate, streamSampleRate))
        {
            return false;
        }

        const std::int64_t maxTimeline = maxTimelineSamplesForRate(sampleRate);
        if (maxTimeline > 0 && (startSample >= maxTimeline || startSample + numSamples > maxTimeline))
            return false;
        if (startSample < prevEnd)
            return false;
        const std::int64_t streamBudgetWithSlack =
            streamMaxTotal > 0
                ? std::min<std::int64_t>(kMaxBufferSamples,
                                         streamMaxTotal + static_cast<std::int64_t>(count))
                : 0;
        if (streamBudgetWithSlack > 0 && runningTotal + numSamples > streamBudgetWithSlack)
            return false;

        const std::uint64_t totalPlanes = static_cast<std::uint64_t>(rawCh) +
                                          (hasProc ? static_cast<std::uint64_t>(procCh) : 0ull);
        const std::uint64_t planeBytes64 = static_cast<std::uint64_t>(numSamples) * sizeof(float);
        if (totalPlanes > static_cast<std::uint64_t>(std::numeric_limits<juce::int64>::max()) / planeBytes64)
            return false;
        const juce::int64 neededBytes = static_cast<juce::int64>(totalPlanes * planeBytes64);
        if (in.getNumBytesRemaining() < neededBytes)
            return false;

        CaptureRegion region;
        region.startSample = startSample;
        region.sampleRate = sampleRate;
        region.validSamples = numSamples;
        region.dirty = dirty;
        region.allowShortDrop = false;
        region.generation = static_cast<std::uint64_t>(genRaw);
        region.rawAudio.setSize(rawCh, numSamples);
        for (int ch = 0; ch < rawCh; ++ch)
            if (!readExactBytes(in, region.rawAudio.getWritePointer(ch), static_cast<size_t>(planeBytes64)))
                return false;

        if (hasProc)
        {
            region.processedAudio.setSize(procCh, numSamples);
            for (int ch = 0; ch < procCh; ++ch)
                if (!readExactBytes(in, region.processedAudio.getWritePointer(ch), static_cast<size_t>(planeBytes64)))
                    return false;
        }

        prevEnd = startSample + numSamples;
        runningTotal += numSamples;
        maxGen = std::max(maxGen, region.generation);
        parsed[startSample] = std::move(region);
    }

    std::uint64_t nextEpoch = 0;
    {
        std::lock_guard<std::mutex> ctrlLock(controlMutex);
        {
            std::lock_guard<std::mutex> lock(regionsMutex);
            if (!parsed.empty() && !prepared)
            {
                captureSampleRate = streamSampleRate;
                captureSampleRateAtomic.store(streamSampleRate, std::memory_order_release);
                maxTotalCapturedSamples.store(streamMaxTotal, std::memory_order_release);
            }
            else if (!parsed.empty() && prepared && isValidSampleRate(captureSampleRate) &&
                     !juce::approximatelyEqual(streamSampleRate, captureSampleRate))
            {
                const std::int64_t hostBudget = maxTotalCapturedSamples.load(std::memory_order_acquire);
                const std::int64_t conversionBudget =
                    hostBudget > 0
                        ? std::min<std::int64_t>(kMaxBufferSamples,
                                                 hostBudget + static_cast<std::int64_t>(parsed.size()))
                        : 0;
                std::map<std::int64_t, CaptureRegion> resampled;
                std::int64_t prevHostEnd = 0;
                std::int64_t totalHostSamples = 0;
                for (auto& [key, src] : parsed)
                {
                    juce::ignoreUnused(key);
                    const auto span = computeMonotonicResampledSpan(
                        src.startSeconds(), src.endSeconds(), captureSampleRate, prevHostEnd);
                    if (span.numSamples <= 0 || span.numSamples > kMaxBufferSamples)
                        return false;
                    if (conversionBudget > 0 && totalHostSamples + span.numSamples > conversionBudget)
                        return false;
                    CaptureRegion dst;
                    dst.sampleRate = captureSampleRate;
                    dst.rawAudio = AudioResampler::resample(
                        src.rawAudio, src.sampleRate, captureSampleRate, static_cast<int>(span.numSamples));
                    dst.validSamples = dst.rawAudio.getNumSamples();
                    if (dst.validSamples <= 0)
                        continue;
                    if (conversionBudget > 0 && totalHostSamples + dst.validSamples > conversionBudget)
                        return false;
                    dst.startSample = span.startSample;
                    const auto maxHostTimeline = maxTimelineSamplesForRate(captureSampleRate);
                    if (maxHostTimeline > 0 &&
                        (dst.startSample >= maxHostTimeline ||
                         dst.validSamples > maxHostTimeline - dst.startSample))
                    {
                        return false;
                    }
                    if (src.hasProcessedAudio())
                    {
                        dst.processedAudio = AudioResampler::resample(
                            src.processedAudio, src.sampleRate, captureSampleRate,
                            static_cast<int>(dst.validSamples));
                    }
                    dst.dirty = src.dirty;
                    dst.generation = src.generation;
                    prevHostEnd = dst.startSample + dst.validSamples;
                    totalHostSamples += dst.validSamples;
                    resampled[dst.startSample] = std::move(dst);
                }
                parsed = std::move(resampled);
            }
            transitionControlToIdleNextGen();
            runtimeControl->finalizeRequestGeneration.store(0, std::memory_order_release);
            runtimeControl->targetRangeActive.store(false, std::memory_order_release);
            drainFifoLocked(nullptr, /*discardAll=*/true, 0);
            regions = std::move(parsed);
            nextRegionGeneration = std::max(nextRegionGeneration, maxGen);
            nextEpoch = snapshotEpoch.fetch_add(1, std::memory_order_acq_rel) + 1;
            updateAtomicMetricsLocked();
            contentRevision.fetch_add(1, std::memory_order_release);
        }
        {
            std::lock_guard<std::mutex> pubLock(publishMutex);
            if (publishedSnapshotEpoch <= nextEpoch)
            {
                publishedSnapshotEpoch = nextEpoch;
                if (currentSnapshot)
                    retiredSnapshots.push_back(std::move(currentSnapshot));
                runtimeControl->activePlaybackPtr.store(nullptr, std::memory_order_seq_cst);
                if (runtimeControl->playbackInFlight.load(std::memory_order_seq_cst) == 0)
                    retiredSnapshots.clear();
                retiredSnapshotCount.store(retiredSnapshots.size(), std::memory_order_release);
            }
        }
    }
    return true;
}

} // namespace pitchnet::capture
