#pragma once

#include "../../JuceHeader.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

class Project;

namespace pitchnet::capture
{

enum class CaptureState : std::uint8_t
{
    Idle = 0,
    WaitingForAudio = 1,
    Capturing = 2,
    Complete = 3
};

struct CaptureRegion
{
    std::int64_t startSample = 0;
    double sampleRate = 44100.0;
    juce::AudioBuffer<float> rawAudio;
    std::int64_t validSamples = 0;
    juce::AudioBuffer<float> processedAudio;
    bool dirty = true;
    bool allowShortDrop = false;
    std::uint64_t generation = 1;

    std::int64_t numSamples() const noexcept { return validSamples; }
    std::int64_t endSample() const noexcept { return startSample + validSamples; }
    double startSeconds() const noexcept
    {
        return sampleRate > 0.0 ? static_cast<double>(startSample) / sampleRate : 0.0;
    }
    double endSeconds() const noexcept
    {
        return sampleRate > 0.0 ? static_cast<double>(endSample()) / sampleRate : 0.0;
    }
    bool hasProcessedAudio() const noexcept
    {
        return processedAudio.getNumSamples() > 0 && processedAudio.getNumChannels() > 0;
    }
};

struct RegionSnapshot
{
    std::int64_t startSample = 0;
    std::int64_t endSample = 0;
    double startSeconds = 0.0;
    double endSeconds = 0.0;
    double sampleRate = 44100.0;
    bool dirty = false;
    bool hasProcessed = false;
    std::uint64_t generation = 0;
};

struct DirtyRegionWorkItem
{
    std::int64_t startSample = 0;
    std::int64_t endSample = 0;
    double sampleRate = 44100.0;
    std::uint64_t generation = 0;
    juce::AudioBuffer<float> rawAudio;
};

struct DrainedChunk
{
    std::int64_t hostStartSample = 0;
    juce::AudioBuffer<float> audio;
    double sampleRate = 44100.0;
};

struct PlaybackSlice
{
    std::int64_t startSample = 0;
    std::int64_t endSample = 0;
    juce::AudioBuffer<float> audio;
};

struct SparsePlaybackTimeline
{
    double sampleRate = 44100.0;
    std::vector<PlaybackSlice> slices;
};

/**
 * Sparse, host-timeline-indexed multi-region capture manager for non-ARA workflows.
 *
 * Threading contract:
 * - processCaptureBlock() and processPlaybackBlock() are audio-thread safe:
 *   zero heap allocations, zero mutexes, zero spinlocks, zero I/O.
 * - Lifetime contract: per JUCE/VST3/ARA host rules, callers must stop
 *   initiating new calls to processCaptureBlock() / processPlaybackBlock()
 *   before destroying MultiRegionCaptureManager or calling prepare(). The
 *   heap-allocated AudioRuntimeControl and 50 ms quiesce wait serve solely as
 *   a backstop for callbacks that have already entered InFlightGuard
 *   (incremented inFlightAudio) before destruction or prepare() starts.
 * - prepare() is lifecycle-only (must not run concurrently with processBlock).
 * - All region-map mutations, draining, analysis dispatch, and serialization
 *   run on the message/non-audio thread guarded by regionsMutex.
 */
class MultiRegionCaptureManager
{
public:
    static constexpr std::uint32_t kMultiRegionCaptureMagic = 0x504E4D52u; // PNMR
    static constexpr int kMultiRegionCaptureVersion = 1;
    static constexpr int kDefaultMaxCaptureSeconds = 300;
    static constexpr int kEdgeFadeSamples = 16;
    static constexpr int kMinSamplesForEdgeFade = 64;
    static constexpr std::int64_t kMaxSerializedRegions = 4096;
    static constexpr double kMaxTimelineHours = 24.0;

    MultiRegionCaptureManager();
    ~MultiRegionCaptureManager();

    // Lifecycle setup (message/host lifecycle thread; not concurrent with processBlock).
    // Returns false without modifying state if sampleRate is invalid or audio stays busy past timeout.
    bool prepare(double sampleRate,
                 int numChannels,
                 int maxBlockSize,
                 int maxCaptureSeconds = kDefaultMaxCaptureSeconds,
                 double ringSeconds = 4.0,
                 const std::function<void()>& onAudioIdle = nullptr,
                 bool* outDrainedFinalized = nullptr,
                 bool* outFinalizedTargeted = nullptr);

    // Capture arming/disarming (message thread safe even while processBlock runs).
    void armCapture(bool* outDrainedFinalized = nullptr,
                    bool* outFinalizedTargeted = nullptr);
    bool armCaptureRange(std::int64_t startSample,
                         std::int64_t endSample,
                         bool* outDrainedFinalized = nullptr,
                         bool* outFinalizedTargeted = nullptr);
    std::optional<std::pair<std::int64_t, std::int64_t>> getArmedTargetRange() const noexcept;
    void stopCapture();

    // Audio-thread capture handoff (lock-free, allocation-free).
    void processCaptureBlock(const juce::AudioBuffer<float>& input,
                             bool hostIsPlaying,
                             std::optional<std::int64_t> hostSamplePosition = std::nullopt) noexcept;
    std::uint64_t getFinalizeRequestGeneration() const noexcept;
    bool shouldFinalize() const noexcept;
    bool finalizeCapture(bool* outWasTargetedRange = nullptr,
                         std::uint64_t expectedGeneration = 0) noexcept;
    bool wasLastArmTargetedRange() const noexcept { return lastArmWasTargetedRange.load(std::memory_order_acquire); }

    // Audio-thread sparse playback (lock-free, allocation-free; output must be pre-sized).
    bool processPlaybackBlock(const juce::AudioBuffer<float>& input,
                              juce::AudioBuffer<float>& output,
                              const juce::AudioPlayHead::PositionInfo* posInfo) noexcept;
    bool hasPlaybackSnapshot() const noexcept
    {
        return runtimeControl->activePlaybackPtr.load(std::memory_order_acquire) != nullptr;
    }
    bool hasRetiredSnapshots() const noexcept
    {
        return retiredSnapshotCount.load(std::memory_order_acquire) > 0;
    }
    bool isTargetedRangeActive() const noexcept
    {
        return runtimeControl->targetRangeActive.load(std::memory_order_acquire);
    }

    // Message-thread draining, region storage, and playback snapshot publishing.
    int drainCapturedChunks(std::vector<DrainedChunk>* outChunks = nullptr,
                            bool* outDrainedFinalized = nullptr,
                            bool* outFinalizedTargeted = nullptr);
    bool ingestRegionAudio(std::int64_t startSample,
                           const juce::AudioBuffer<float>& audio,
                           double sampleRate,
                           bool markDirty = true);
    std::vector<DirtyRegionWorkItem> getDirtyRegions(double minSecondsToKeep = 0.0);
    bool markRegionClean(std::int64_t startSample, std::uint64_t expectedGeneration);
    bool isRegionCurrentAndDirty(std::int64_t startSample, std::uint64_t expectedGeneration) const;
    int markRangeDirty(std::int64_t startSample, std::int64_t endSample);
    bool hasRegionIntersecting(std::int64_t startSample, std::int64_t endSample) const;
    bool setRegionProcessedAudio(std::int64_t startSample,
                                 const juce::AudioBuffer<float>& processed,
                                 double processedRate);
    void syncProcessedAudioFromProject(const Project& project);
    void publishPlaybackSnapshot(double hostSampleRate);

    // Inspection & maintenance.
    std::vector<RegionSnapshot> getRegionSnapshots() const;
    size_t getRegionCount() const;
    size_t getRegionCountAtomic() const noexcept
    {
        return atomicRegionCount.load(std::memory_order_acquire);
    }
    std::vector<std::pair<double, double>> getPlaybackRegionRangesSeconds() const;
    std::uint64_t getContentRevision() const noexcept { return contentRevision.load(std::memory_order_acquire); }
    double getSampleRate() const noexcept { return captureSampleRateAtomic.load(std::memory_order_acquire); }
    CaptureState getState() const noexcept
    {
        return controlState(runtimeControl->captureControl.load(std::memory_order_acquire));
    }
    std::uint64_t getDroppedBlockCount() const noexcept
    {
        return runtimeControl->droppedBlocks.load(std::memory_order_relaxed);
    }
    std::int64_t getTotalCapturedSamples() const;
    std::int64_t getTotalCapturedSamplesAtomic() const noexcept
    {
        return atomicTotalCapturedSamples.load(std::memory_order_acquire);
    }
    std::int64_t getMaxTotalCapturedSamples() const noexcept
    {
        return maxTotalCapturedSamples.load(std::memory_order_acquire);
    }
    void clearAllRegions();
    void reclaimRetiredSnapshots();

    // Bounds-checked binary trailer persistence.
    bool serializeRegions(juce::OutputStream& out) const;
    bool deserializeRegions(juce::InputStream& in);

    void setMaxCaptureSeconds(int seconds);

private:
    struct ChunkDesc
    {
        std::int64_t hostStartSample = 0;
        int numSamples = 0;
        int numChannels = 0;
        std::uint64_t generation = 0;
        bool targeted = false;
    };

    static constexpr int kDescRingCapacity = 4096;
    static constexpr std::uint64_t kMaxSafeGeneration =
        static_cast<std::uint64_t>(std::numeric_limits<juce::int64>::max()) - 1048576ull;

    struct AudioRuntimeControl
    {
        std::atomic<int> playbackInFlight{0};
        std::atomic<int> captureInFlight{0};
        std::atomic<bool> preparing{false};
        std::atomic<const SparsePlaybackTimeline*> activePlaybackPtr{nullptr};
        std::int64_t playbackReadPosition = 0;
        bool playbackReadPositionValid = false;

        // Capture-side audio-thread state kept in heap control block so
        // destructor timeout cannot UAF a stalled processCaptureBlock().
        std::atomic<std::uint64_t> captureControl{makeControl(1, CaptureState::Idle, false)};
        std::atomic<std::uint64_t> finalizeRequestGeneration{0};
        std::atomic<bool> targetRangeActive{false};
        std::atomic<std::int64_t> targetStartSample{0};
        std::atomic<std::int64_t> targetEndSample{0};
        std::atomic<std::uint64_t> droppedBlocks{0};

        std::optional<std::int64_t> audioExpectedHostPos;
        std::int64_t audioFallbackCursor = 0;
        std::uint64_t audioObservedGeneration = 0;

        juce::AbstractFifo sampleFifo{1};
        juce::AudioBuffer<float> sampleRing;
        juce::AbstractFifo descFifo{1};
        std::vector<ChunkDesc> descRing;
    };

    // Bits 0..1: CaptureState, Bit 2: targetedRange, Bits 3..63: monotonic generation (>= 1).
    static constexpr std::uint64_t makeControl(std::uint64_t gen,
                                               CaptureState st,
                                               bool targeted = false) noexcept
    {
        return (gen << 3) |
               (targeted ? 0x4ull : 0x0ull) |
               (static_cast<std::uint64_t>(st) & 0x3ull);
    }
    static constexpr std::uint64_t controlGen(std::uint64_t ctrl) noexcept
    {
        return ctrl >> 3;
    }
    static constexpr bool controlTargeted(std::uint64_t ctrl) noexcept
    {
        return (ctrl & 0x4ull) != 0;
    }
    static constexpr CaptureState controlState(std::uint64_t ctrl) noexcept
    {
        return static_cast<CaptureState>(ctrl & 0x3ull);
    }
    std::uint64_t transitionControlToIdleNextGen(std::uint64_t* outPrevCtrl = nullptr) noexcept;
    std::uint64_t allocateGenerationLocked() noexcept;
    void updateAtomicMetricsLocked() noexcept;
    bool waitForAudioIdle(std::chrono::milliseconds timeout) const noexcept;

    bool ingestSamplesLocked(std::int64_t hostStartSample,
                             const juce::AudioBuffer<float>& audio,
                             double sampleRate,
                             bool markDirty,
                             bool allowShortDrop = false);
    std::int64_t computeTotalSamplesLocked() const noexcept;
    void writeToFifoAudioThread(AudioRuntimeControl& rt,
                                const juce::AudioBuffer<float>& input,
                                int srcOffset,
                                int numSamples,
                                std::int64_t hostStartSample,
                                std::uint64_t gen,
                                bool targeted) noexcept;
    void drainFifoLocked(std::vector<DrainedChunk>* outChunks, bool discardAll, std::uint64_t expectedGen);
    static void retainLeakedRuntime(std::shared_ptr<const SparsePlaybackTimeline> current,
                                    std::vector<std::shared_ptr<const SparsePlaybackTimeline>>& retired,
                                    std::unique_ptr<AudioRuntimeControl> control);
    static void sweepLeakedRuntimes();

    std::atomic<bool> lastArmWasTargetedRange{false};
    std::atomic<double> captureSampleRateAtomic{44100.0};
    std::atomic<int> maxCaptureSecondsConfig{kDefaultMaxCaptureSeconds};
    std::atomic<std::int64_t> maxTotalCapturedSamples{static_cast<std::int64_t>(44100) * kDefaultMaxCaptureSeconds};
    std::atomic<std::uint64_t> contentRevision{0};
    std::atomic<size_t> atomicRegionCount{0};
    std::atomic<std::int64_t> atomicTotalCapturedSamples{0};

    int preparedChannels = 0;
    double captureSampleRate = 44100.0;
    bool prepared = false;

    // Non-audio-thread control mutex serializing prepare/arm/stop/drain/clear/deserialize.
    // Lock order: controlMutex -> {regionsMutex, publishMutex}. Never acquired on audio thread.
    mutable std::mutex controlMutex;

    // Sparse region map protected by regionsMutex (never acquired on the audio thread).
    mutable std::mutex regionsMutex;
    std::map<std::int64_t, CaptureRegion> regions;
    std::uint64_t nextRegionGeneration = 1;

    // Lock-free playback snapshot publication with safe deferred reclamation.
    mutable std::mutex publishMutex;
    std::atomic<std::uint64_t> snapshotEpoch{0};
    std::uint64_t publishedSnapshotEpoch = 0;
    std::shared_ptr<const SparsePlaybackTimeline> currentSnapshot;
    std::vector<std::shared_ptr<const SparsePlaybackTimeline>> retiredSnapshots;
    std::atomic<size_t> retiredSnapshotCount{0};
    std::unique_ptr<AudioRuntimeControl> runtimeControl = std::make_unique<AudioRuntimeControl>();

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(MultiRegionCaptureManager)
};

} // namespace pitchnet::capture
