/* Event-only CLOCK_MONOTONIC witness. No kernels, tensor/framework, HES or reset.
 * A successful short probe qualifies only these observed event clock witnesses.
 * Event2.deviceTimestamp normalization remains unknown before actual execution.
 */
#define _POSIX_C_SOURCE 200809L
#include <cuda_runtime_api.h>
#include <cupti.h>
#include <cupti_activity.h>
#include <cupti_callbacks.h>
#include <cupti_driver_cbid.h>
#include <cupti_runtime_cbid.h>
/* cupti.h already includes both generated CUDA parameter metadata headers. */
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define PAIRS 16
#define EVENTS (2 * PAIRS)
#define CALLBACK_CAP 256
#define RECORD_CAP 64
#define BUFFER_COUNT 4
#define BUFFER_BYTES 65536
#define POLL_NS 100000
#define QUERY_TIMEOUT_NS UINT64_C(500000000)
#define ELAPSED_ABS_NS 2000
#define ELAPSED_REL_PPM 50

#define PARAM_LAYOUT(type,event,stream) \
    _Static_assert(offsetof(type,event)==0 && offsetof(type,stream)==sizeof(uintptr_t) && \
        sizeof(((type*)0)->event)==sizeof(uintptr_t) && \
        sizeof(((type*)0)->stream)==sizeof(uintptr_t), "Actual CUDA record callback parameter ABI")
PARAM_LAYOUT(cudaEventRecord_v3020_params,event,stream);
PARAM_LAYOUT(cudaEventRecord_ptsz_v7000_params,event,stream);
PARAM_LAYOUT(cudaEventRecordWithFlags_v11010_params,event,stream);
PARAM_LAYOUT(cudaEventRecordWithFlags_ptsz_v11010_params,event,stream);
PARAM_LAYOUT(cuEventRecord_params,hEvent,hStream);
PARAM_LAYOUT(cuEventRecord_ptsz_params,hEvent,hStream);
PARAM_LAYOUT(cuEventRecordWithFlags_params,hEvent,hStream);
PARAM_LAYOUT(cuEventRecordWithFlags_ptsz_params,hEvent,hStream);

typedef struct {
    uint32_t ordinal, domain, cbid, correlation, context;
    uintptr_t handle, stream;
    CUcontext context_handle;
} ApiRecord;
typedef struct {
    uint32_t correlation, context, stream, event, device;
    uint64_t stamp, sync_id;
} EventRecord;
typedef struct {
    uintptr_t handle;
    uint64_t enqueue_before, enqueue_after, query_complete_after;
    EventRecord record;
    uint32_t matches, callback_aliases;
} Witness;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static _Alignas(64) uint8_t buffers[BUFFER_COUNT][BUFFER_BYTES];
static uint8_t buffer_busy[BUFFER_COUNT];
static ApiRecord callbacks[CALLBACK_CAP];
static EventRecord records[RECORD_CAP];
static uint32_t callback_count, record_count, overflow, unexpected_kind;
static atomic_uint_fast64_t timestamp_calls;
static _Thread_local uint32_t marked_ordinal;

static uint64_t monotonic_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return 0;
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}
static uint64_t CUPTIAPI timestamp_callback(void) {
    atomic_fetch_add_explicit(&timestamp_calls, 1, memory_order_relaxed);
    return monotonic_ns();
}
static int event_cbid(CUpti_CallbackDomain domain, CUpti_CallbackId cbid) {
    if (domain == CUPTI_CB_DOMAIN_RUNTIME_API)
        return cbid == CUPTI_RUNTIME_TRACE_CBID_cudaEventRecord_v3020 ||
            cbid == CUPTI_RUNTIME_TRACE_CBID_cudaEventRecord_ptsz_v7000 ||
            cbid == CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_v11010 ||
            cbid == CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_ptsz_v11010;
    if (domain == CUPTI_CB_DOMAIN_DRIVER_API)
        return cbid == CUPTI_DRIVER_TRACE_CBID_cuEventRecord ||
            cbid == CUPTI_DRIVER_TRACE_CBID_cuEventRecord_ptsz ||
            cbid == CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags ||
            cbid == CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags_ptsz;
    return 0;
}
static void CUPTIAPI api_callback(void *unused, CUpti_CallbackDomain domain,
        CUpti_CallbackId cbid, const void *raw) {
    (void)unused;
    const CUpti_CallbackData *data = raw;
    if (!marked_ordinal || !event_cbid(domain, cbid) ||
            data->callbackSite != CUPTI_API_EXIT) return;
    /* Reviewed generated runtime/driver parameter structs both begin with
     * the opaque event and stream pointers. Copy while callback data is valid. */
    uintptr_t pair[2];
    int code;
    memcpy(pair, data->functionParams, sizeof(pair));
    memcpy(&code, data->functionReturnValue, sizeof(code));
    pthread_mutex_lock(&lock);
    if (code || callback_count == CALLBACK_CAP) overflow++;
    else callbacks[callback_count++] = (ApiRecord){marked_ordinal,
        (uint32_t)domain, (uint32_t)cbid, data->correlationId, data->contextUid,
        pair[0], pair[1], data->context};
    pthread_mutex_unlock(&lock);
}
static void CUPTIAPI buffer_request(uint8_t **buffer, size_t *size, size_t *maximum) {
    *buffer = NULL; *size = 0; *maximum = 0;
    pthread_mutex_lock(&lock);
    for (unsigned i = 0; i < BUFFER_COUNT; i++) if (!buffer_busy[i]) {
        buffer_busy[i] = 1; *buffer = buffers[i]; *size = BUFFER_BYTES; break;
    }
    if (!*buffer) overflow++;
    pthread_mutex_unlock(&lock);
}
static void sink_record(const CUpti_Activity *record) {
    pthread_mutex_lock(&lock);
    if (record->kind != CUPTI_ACTIVITY_KIND_CUDA_EVENT) unexpected_kind++;
    else if (record_count == RECORD_CAP) overflow++;
    else {
        const CUpti_ActivityCudaEvent2 *event = (const void *)record;
        records[record_count++] = (EventRecord){event->correlationId,
            event->contextId, event->streamId, event->eventId, event->deviceId,
            event->deviceTimestamp, event->cudaEventSyncId};
    }
    pthread_mutex_unlock(&lock);
}
static void CUPTIAPI buffer_complete(CUcontext context, uint32_t stream,
        uint8_t *buffer, size_t size, size_t valid) {
    (void)context; (void)stream; (void)size;
    CUpti_Activity *record = NULL;
    CUptiResult code;
    while ((code = cuptiActivityGetNextRecord(buffer, valid, &record)) == CUPTI_SUCCESS)
        sink_record(record);
    pthread_mutex_lock(&lock);
    if (code != CUPTI_ERROR_MAX_LIMIT_REACHED) overflow++;
    for (unsigned i = 0; i < BUFFER_COUNT; i++) if (buffer == buffers[i]) buffer_busy[i] = 0;
    pthread_mutex_unlock(&lock);
}
static int associate(Witness *w, uint32_t ordinal) {
    w->matches = 0;
    for (uint32_t r = 0; r < record_count; r++) {
        unsigned own_record = 0;
        for (uint32_t c = 0; c < callback_count; c++) {
            const ApiRecord *a = &callbacks[c];
            if (a->ordinal == ordinal && a->handle == w->handle &&
                    a->context == records[r].context && a->correlation == records[r].correlation)
                own_record = 1;
        }
        if (!own_record) continue;
        unsigned matches = 0, domains = 0;
        for (uint32_t c = 0; c < callback_count; c++) {
            const ApiRecord *a = &callbacks[c];
            if (a->context == records[r].context && a->correlation == records[r].correlation) {
                /* Nested runtime/driver callbacks may alias the same physical
                 * event operation. Each domain may appear once, with the exact
                 * same marked ordinal/handle/context; they are one identity. */
                if (a->ordinal != ordinal || a->handle != w->handle ||
                        (domains & (1U << a->domain))) return 0;
                domains |= 1U << a->domain; matches++;
            }
        }
        if (matches >= 1 && matches <= 2) {
            w->record = records[r]; w->matches++; w->callback_aliases = matches;
        }
        else if (matches > 2) return 0;
    }
    return w->matches == 1 && w->record.stamp != 0 &&
        w->enqueue_before <= w->enqueue_after &&
        w->enqueue_before <= w->record.stamp && w->record.stamp <= w->query_complete_after;
}
static int elapsed_agrees(uint64_t a, uint64_t b, double cuda_ms) {
    if (b <= a || !isfinite(cuda_ms) || cuda_ms <= 0) return 0;
    double ns = cuda_ms * 1e6, delta = (double)(b - a);
    return fabs(delta - ns) <= ELAPSED_ABS_NS + delta * ELAPSED_REL_PPM / 1e6;
}
static void nap(uint64_t ns) {
    struct timespec delay = {(time_t)(ns / UINT64_C(1000000000)),
        (long)(ns % UINT64_C(1000000000))};
    while (nanosleep(&delay, &delay) && errno == EINTR) {}
}
static int record_witness(cudaEvent_t event, uint32_t ordinal, Witness *w) {
    w->handle = (uintptr_t)event;
    marked_ordinal = ordinal;
    w->enqueue_before = monotonic_ns();
    cudaError_t code = cudaEventRecordWithFlags(event, NULL, cudaEventRecordDefault);
    w->enqueue_after = monotonic_ns();
    marked_ordinal = 0;
    if (code != cudaSuccess) return (int)code;
    uint64_t deadline = w->enqueue_before + QUERY_TIMEOUT_NS;
    while ((code = cudaEventQuery(event)) == cudaErrorNotReady) {
        if (monotonic_ns() >= deadline) return -1;
        nap(POLL_NS);
    }
    w->query_complete_after = monotonic_ns();
    return code == cudaSuccess ? 0 : (int)code;
}

/* One process, one already admitted physical UUID. Caller retains seven inherited
 * lease FDs, pins this binary/API closure and supplies an exclusive output FD. */
int baseline32k_event_probe(const char *expected_uuid, int physical_rank, int output_fd) {
    static const unsigned delay_ms[8] = {1, 5, 10, 25, 50, 100, 250, 500};
    const char *failure = NULL;
    int failure_code = 0, registered = 0, subscribed = 0, enabled = 0;
    unsigned version = 0;
    uint32_t resolved_context=0,resolved_stream=0;
    CUpti_SubscriberHandle subscriber = NULL;
    cudaEvent_t event[EVENTS] = {0};
    Witness witness[EVENTS] = {{0}};
    float elapsed[PAIRS] = {0};
    uint64_t clock_before[3] = {0}, clock_stamp[3] = {0}, clock_after[3] = {0};
    size_t dropped_global = 0, dropped_context = 0;
    struct cudaDeviceProp props;
    memset(&props, 0, sizeof(props));
    char actual_uuid[41] = {0};
    unsigned created = 0;
    uint64_t started = monotonic_ns();
#define CUPTI_CHECK(call) do { CUptiResult result = (call); if (result != CUPTI_SUCCESS) { \
    failure = #call; failure_code = (int)result; goto done; } } while (0)
#define CUDA_CHECK(call) do { cudaError_t result = (call); if (result != cudaSuccess) { \
    failure = #call; failure_code = (int)result; goto done; } } while (0)
    if (physical_rank < 0 || physical_rank >= 6 || !expected_uuid || strlen(expected_uuid) != 40) {
        failure = "Invalid fixed physical GPU/UUID"; goto done;
    }
    CUPTI_CHECK(cuptiGetVersion(&version));
    CUPTI_CHECK(cuptiActivityRegisterTimestampCallback(timestamp_callback));
    size_t device_buffer = BUFFER_BYTES, device_pool_limit = BUFFER_COUNT;
    CUPTI_CHECK(cuptiActivitySetAttribute(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_SIZE,
        &(size_t){sizeof(device_buffer)}, &device_buffer));
    CUPTI_CHECK(cuptiActivitySetAttribute(CUPTI_ACTIVITY_ATTR_DEVICE_BUFFER_POOL_LIMIT,
        &(size_t){sizeof(device_pool_limit)}, &device_pool_limit));
    CUPTI_CHECK(cuptiActivityRegisterCallbacks(buffer_request, buffer_complete)); registered = 1;
    CUPTI_CHECK(cuptiSubscribe(&subscriber, api_callback, NULL)); subscribed = 1;
    const CUpti_CallbackId runtime_ids[] = {CUPTI_RUNTIME_TRACE_CBID_cudaEventRecord_v3020,
        CUPTI_RUNTIME_TRACE_CBID_cudaEventRecord_ptsz_v7000,
        CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_v11010,
        CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_ptsz_v11010};
    const CUpti_CallbackId driver_ids[] = {CUPTI_DRIVER_TRACE_CBID_cuEventRecord,
        CUPTI_DRIVER_TRACE_CBID_cuEventRecord_ptsz, CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags,
        CUPTI_DRIVER_TRACE_CBID_cuEventRecordWithFlags_ptsz};
    for (unsigned i = 0; i < 4; i++) {
        CUPTI_CHECK(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, runtime_ids[i]));
        CUPTI_CHECK(cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, driver_ids[i]));
    }
    CUPTI_CHECK(cuptiActivityEnableCudaEventDeviceTimestamps(1));
    CUPTI_CHECK(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CUDA_EVENT)); enabled = 1;
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
    const unsigned char *u = (const void *)props.uuid.bytes;
    snprintf(actual_uuid, sizeof(actual_uuid),
        "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        u[0],u[1],u[2],u[3],u[4],u[5],u[6],u[7],u[8],u[9],u[10],u[11],u[12],u[13],u[14],u[15]);
    if (strcmp(actual_uuid, expected_uuid) ||
            (physical_rank == 0 || physical_rank == 1 || physical_rank == 5 ?
             props.major != 12 || props.minor != 0 : props.major != 8 || props.minor != 9)) {
        failure = "Actual pinned UUID/SM120-or-SM89 mismatch"; goto done;
    }
    for (unsigned i = 0; i < EVENTS; i++) {
        CUDA_CHECK(cudaEventCreateWithFlags(&event[i], cudaEventDefault)); created++;
    }
    for (unsigned i = 0; i < PAIRS; i++) {
        if (i == 0 || i == 8) {
            unsigned c = i / 8;
            clock_before[c] = monotonic_ns(); CUPTI_CHECK(cuptiGetTimestamp(&clock_stamp[c]));
            clock_after[c] = monotonic_ns();
        }
        failure_code = record_witness(event[2*i], 2*i+1, &witness[2*i]);
        if (failure_code) { failure = "First event record/query"; goto done; }
        nap((uint64_t)delay_ms[i % 8] * UINT64_C(1000000));
        failure_code = record_witness(event[2*i+1], 2*i+2, &witness[2*i+1]);
        if (failure_code) { failure = "Second event record/query"; goto done; }
        CUDA_CHECK(cudaEventElapsedTime(&elapsed[i], event[2*i], event[2*i+1]));
    }
    clock_before[2] = monotonic_ns(); CUPTI_CHECK(cuptiGetTimestamp(&clock_stamp[2]));
    clock_after[2] = monotonic_ns();
    /* Query-complete witnesses already establish device completion. No added fence. */
    CUPTI_CHECK(cuptiActivityFlushAll(0));
    CUPTI_CHECK(cuptiActivityGetNumDroppedRecords(NULL, 0, &dropped_global));
    if (callback_count && callbacks[0].context_handle)
        CUPTI_CHECK(cuptiActivityGetNumDroppedRecords(callbacks[0].context_handle, 0, &dropped_context));
    if (version < 130000 || !atomic_load(&timestamp_calls) || overflow || unexpected_kind ||
            dropped_global || dropped_context || record_count != EVENTS) {
        failure = "Version/provider/pool/drop/record-count witness"; goto done;
    }
    CUPTI_CHECK(cuptiGetContextId(callbacks[0].context_handle,&resolved_context));
    CUPTI_CHECK(cuptiGetStreamIdEx(callbacks[0].context_handle,NULL,0,&resolved_stream));
    for (unsigned i = 0; i < 3; i++) if (!(clock_before[i] <= clock_stamp[i] && clock_stamp[i] <= clock_after[i])) {
        failure = "cuptiGetTimestamp not within CLOCK_MONOTONIC call bracket"; goto done;
    }
    for (unsigned i = 0; i < EVENTS; i++) {
        if (!associate(&witness[i], i+1)) { failure = "Missing/ambiguous/event-timestamp host bounds"; goto done; }
        if (witness[i].record.context!=resolved_context || witness[i].record.stream!=resolved_stream) {
            failure="Actual callback context/legacy-default-stream CUPTI ID join";goto done;
        }
        if (i && (witness[i].record.context != witness[0].record.context ||
                witness[i].record.stream != witness[0].record.stream ||
                witness[i].record.device != witness[0].record.device ||
                witness[i].record.stamp <= witness[i-1].record.stamp)) {
            failure = "Event context/stream/device continuity or timestamp reversal"; goto done;
        }
        for (unsigned j = 0; j < i; j++) if (witness[j].record.sync_id == witness[i].record.sync_id ||
                witness[j].record.event == witness[i].record.event || witness[j].handle == witness[i].handle) {
            failure = "Repeated opaque event identity"; goto done;
        }
    }
    for (unsigned i = 0; i < PAIRS; i++) if (!elapsed_agrees(witness[2*i].record.stamp,
            witness[2*i+1].record.stamp, elapsed[i])) {
        failure = "Device timestamp versus CUDA event elapsed tolerance"; goto done;
    }
done:
    if (enabled) {
        CUptiResult code = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CUDA_EVENT);
        if (code != CUPTI_SUCCESS && !failure) { failure = "Activity disable"; failure_code = code; }
    }
    if (registered) {
        CUptiResult code = cuptiActivityFlushAll(0);
        if (code != CUPTI_SUCCESS && !failure) { failure = "Complete-only final flush"; failure_code = code; }
    }
    if (subscribed) {
        CUptiResult code = cuptiUnsubscribe(subscriber);
        if (code != CUPTI_SUCCESS && !failure) { failure = "Unsubscribe"; failure_code = code; }
    }
    if (registered) {
        size_t late_global=0,late_context=0;
        CUptiResult code=cuptiActivityGetNumDroppedRecords(NULL,0,&late_global);
        if (code!=CUPTI_SUCCESS && !failure) {failure="Final global drop query";failure_code=code;}
        if (callback_count && callbacks[0].context_handle) {
            code=cuptiActivityGetNumDroppedRecords(callbacks[0].context_handle,0,&late_context);
            if (code!=CUPTI_SUCCESS && !failure) {failure="Final context drop query";failure_code=code;}
        }
        dropped_global+=late_global;dropped_context+=late_context;
        if (!failure && (overflow || unexpected_kind || dropped_global || dropped_context ||
                record_count!=EVENTS || callback_count<EVENTS || callback_count>2*EVENTS))
            failure="Final drain overflow/drop/count witness";
    }
    for (unsigned i = 0; i < EVENTS; i++) if (witness[i].query_complete_after)
        if (!associate(&witness[i],i+1) && !failure) failure="Final event identity/placement witness";
    for (unsigned i = 0; i < created; i++) {
        cudaError_t code = cudaEventDestroy(event[i]);
        if (code != cudaSuccess && !failure) { failure = "Event destroy"; failure_code = code; }
    }
    /* Do not cuptiFinalize/dlclose: Finalize itself synchronizes contexts. Static
     * buffers and callback code remain alive through this bounded process exit. */
    FILE *out = fdopen(dup(output_fd), "w");
    if (!out) return 3;
    fprintf(out, "{\"schema\":\"baseline32k_CUPTI_event_clock_probe_v1\",\"physical_gpu\":%d,"
        "\"actual_UUID\":\"%s\",\"SM\":[%d,%d],\"CUPTI_API_version\":%u,"
        "\"passed\":%s,\"timestamp_mapping_qualified_for_observed_probe\":%s,"
        "\"full600_clock_mapping_qualified\":false,\"failure\":", physical_rank, actual_uuid,
        props.major, props.minor, version, failure ? "false" : "true", failure ? "false" : "true");
    if (failure) fprintf(out, "\"%s\"", failure); else fputs("null", out);
    fprintf(out, ",\"failure_code\":%d,\"timestamp_callback_calls\":%" PRIuFAST64
        ",\"callback_count\":%u,\"activity_count\":%u,\"overflow\":%u,"
        "\"unexpected_activity_kinds\":%u,\"dropped_global\":%zu,\"dropped_context\":%zu,"
        "\"CUDA_event_pairs\":%d,\"kernel_trace\":false,\"HES\":false,\"added_CUDA_fences\":0,"
        "\"pool_host_bytes\":%d,\"configured_device_pool_bytes\":%d,\"elapsed_absolute_tolerance_ns\":%d,\"elapsed_relative_tolerance_ppm\":%d,"
        "\"host_seconds\":%.9f,\"clock_samples\":[", failure_code, atomic_load(&timestamp_calls),
        callback_count, record_count, overflow, unexpected_kind, dropped_global, dropped_context,
        PAIRS, BUFFER_COUNT*BUFFER_BYTES, BUFFER_COUNT*BUFFER_BYTES, ELAPSED_ABS_NS, ELAPSED_REL_PPM,
        (monotonic_ns()-started)/1e9);
    for (unsigned i = 0; i < 3; i++) fprintf(out, "%s{\"before_ns\":%" PRIu64
        ",\"cupti_ns\":%" PRIu64 ",\"after_ns\":%" PRIu64 "}", i ? "," : "",
        clock_before[i], clock_stamp[i], clock_after[i]);
    fputs("],\"events\":[", out);
    for (unsigned i = 0; i < EVENTS; i++) {
        Witness *w = &witness[i];
        fprintf(out, "%s{\"ordinal\":%u,\"opaque_handle\":%" PRIuPTR ",\"enqueue_before_ns\":%" PRIu64
            ",\"enqueue_after_ns\":%" PRIu64 ",\"query_complete_after_ns\":%" PRIu64
            ",\"unique_matches\":%u,\"callback_aliases\":%u,\"correlationId\":%u,\"contextId\":%u,\"streamId\":%u,"
            "\"eventId\":%u,\"deviceId\":%u,\"deviceTimestamp\":%" PRIu64 ",\"cudaEventSyncId\":%" PRIu64 "}",
            i ? "," : "", i+1, w->handle, w->enqueue_before, w->enqueue_after, w->query_complete_after,
            w->matches, w->callback_aliases, w->record.correlation, w->record.context, w->record.stream, w->record.event,
            w->record.device, w->record.stamp, w->record.sync_id);
    }
    fputs("],\"pairs\":[", out);
    for (unsigned i = 0; i < PAIRS; i++) fprintf(out, "%s{\"first_ordinal\":%u,\"last_ordinal\":%u,"
        "\"host_sleep_requested_ms\":%u,\"CUDA_elapsed_ms\":%.9g}", i ? "," : "", 2*i+1, 2*i+2,
        delay_ms[i%8], (double)elapsed[i]);
    fputs("]}\n", out);
    int write_failed = ferror(out);
    if (fclose(out)) write_failed = 1;
    return write_failed ? 3 : failure ? 2 : 0;
}

#ifdef CPU_PROOF
int main(void) {
    /* The linker discards unreachable GPU/CUPTI API bodies; only these exact
     * production scalar callback/association/acceptance functions execute. */
    uintptr_t params[] = {1234, 5678}; int success = 0;
    CUpti_CallbackData data = {0};
    data.callbackSite = CUPTI_API_EXIT; data.functionParams = params;
    data.functionReturnValue = &success; data.correlationId = 17; data.contextUid = 9;
    marked_ordinal = 1;
    api_callback(NULL, CUPTI_CB_DOMAIN_RUNTIME_API,
        CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_v11010, &data);
    CUpti_ActivityCudaEvent2 event = {0};
    event.kind = CUPTI_ACTIVITY_KIND_CUDA_EVENT; event.correlationId = 17;
    event.contextId = 9; event.streamId = 11; event.eventId = 12; event.deviceId = 0;
    event.deviceTimestamp = 110; event.cudaEventSyncId = 13;
    sink_record((const void *)&event);
    Witness w = {.handle=1234, .enqueue_before=100, .enqueue_after=105, .query_complete_after=120};
    if (!associate(&w,1) || w.record.stamp != 110 || callback_count != 1 || record_count != 1) return 1;
    callbacks[callback_count]=callbacks[0];callbacks[callback_count].ordinal=2;
    callbacks[callback_count++].correlation=18;
    records[record_count]=records[0];records[record_count++].correlation=18;
    if (!associate(&w,1)) return 13;
    callback_count--;record_count--;
    w.handle++; if (associate(&w,1)) return 2; w.handle--;
    w.enqueue_before = 111; if (associate(&w,1)) return 3; w.enqueue_before=100;
    w.query_complete_after=109; if (associate(&w,1)) return 4; w.query_complete_after=120;
    callbacks[callback_count++] = callbacks[0]; if (associate(&w,1)) return 5; callback_count--;
    callbacks[callback_count]=callbacks[0];callbacks[callback_count++].domain=CUPTI_CB_DOMAIN_DRIVER_API;
    if (!associate(&w,1) || w.callback_aliases != 2) return 12;
    callback_count--;
    event.deviceTimestamp=0; records[0].stamp=0; if (associate(&w,1)) return 6; records[0].stamp=110;
    records[record_count++]=records[0]; if (associate(&w,1)) return 7; record_count--;
    if (!elapsed_agrees(1000000,11000000,10.0) || elapsed_agrees(2,1,1) ||
        elapsed_agrees(1,2,NAN) || elapsed_agrees(1000000,11000000,10.1)) return 8;
    callback_count=CALLBACK_CAP; api_callback(NULL,CUPTI_CB_DOMAIN_RUNTIME_API,
        CUPTI_RUNTIME_TRACE_CBID_cudaEventRecordWithFlags_v11010,&data);
    record_count=RECORD_CAP; sink_record((const void *)&event);
    if (overflow != 2) return 9;
    for (unsigned i=0;i<BUFFER_COUNT;i++) {uint8_t *b;size_t s,m;buffer_request(&b,&s,&m);if(!b||s!=BUFFER_BYTES||m) return 10;}
    uint8_t *b;size_t s,m;buffer_request(&b,&s,&m);if(b||s||m||overflow!=3) return 11;
    puts("{\"pure_C_checks\":20,\"GPU_calls\":0,\"CUPTI_API_calls\":0}");
    return 0;
}
#endif
