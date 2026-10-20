#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

/* Host-only waiter for the frozen fork_worker.py task/reply protocol. */
static double monotonic_seconds(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value)) { perror("clock_gettime"); exit(1); }
    return value.tv_sec + value.tv_nsec * 1e-9;
}

static int timeout_remaining(int fd, double expires) {
    double remaining = expires - monotonic_seconds();
    if (remaining <= 0) { errno = ETIMEDOUT; return -1; }
    struct timeval value = {.tv_sec = (time_t)remaining,
        .tv_usec = (suseconds_t)((remaining - (time_t)remaining) * 1e6)};
    if (!value.tv_sec && !value.tv_usec) value.tv_usec = 1;
    return setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &value, sizeof(value)) ||
           setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &value, sizeof(value)) ? -1 : 0;
}

static int safe_id(const char *value) {
    if (!*value) return 0;
    for (; *value; ++value)
        if (!isalnum((unsigned char)*value) && *value != '_' && *value != '-') return 0;
    return 1;
}

static void whitespace(char **value) {
    while (isspace((unsigned char)**value)) ++*value;
}

static int reply_code(char *reply, size_t length, int *code) {
    if (memchr(reply, '\0', length)) return -1;
    reply[length] = '\0';
    char *value = reply, *end;
    whitespace(&value);
    if (*value++ != '{') return -1;
    whitespace(&value);
    const char *key = "\"exit_code\"";
    if (strncmp(value, key, strlen(key))) return -1;
    value += strlen(key); whitespace(&value);
    if (*value++ != ':') return -1;
    whitespace(&value);
    char *digits = value + (*value == '-');
    if (!isdigit((unsigned char)*digits) || (*digits == '0' && isdigit((unsigned char)digits[1]))) return -1;
    errno = 0;
    long parsed = strtol(value, &end, 10);
    if (errno || end == value || parsed < -64 || parsed > 255) return -1;
    value = end; whitespace(&value);
    if (*value++ != '}') return -1;
    whitespace(&value);
    if (value != reply + length) return -1;
    *code = (int)parsed;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 10 || strcmp(argv[1], "task") || strcmp(argv[2], "--directory") ||
        strcmp(argv[4], "--instance") || strcmp(argv[6], "--episode-key") ||
        strcmp(argv[8], "--deadline") || !safe_id(argv[5]) || !safe_id(argv[7])) {
        fputs("Require the frozen host task-command layout and safe task IDs\n", stderr); return 1;
    }
    char *end;
    errno = 0;
    double deadline = strtod(argv[9], &end);
    if (errno || end == argv[9] || *end || !isfinite(deadline)) {
        fputs("Require a finite absolute monotonic deadline\n", stderr); return 1;
    }
    double now = monotonic_seconds(), expires = (deadline > now ? deadline : now) + 16;
    char message[4096];
    int length = snprintf(message, sizeof(message),
        "{\"instance_id\": \"%s\", \"episode_key\": \"%s\", \"deadline\": %s}\n",
        argv[5], argv[7], argv[9]);
    if (length < 0 || (size_t)length >= sizeof(message)) {
        fputs("Task request exceeds the frozen4096-byte RPC frame\n", stderr); return 1;
    }
    int directory = open(argv[3], O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (directory < 0) { perror("open task directory"); return 1; }
    int client = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (client < 0) { perror("socket"); close(directory); return 1; }
    struct sockaddr_un address = {.sun_family = AF_UNIX};
    int size = snprintf(address.sun_path, sizeof(address.sun_path), "/proc/self/fd/%d/fork.sock", directory);
    if (size < 0 || (size_t)size >= sizeof(address.sun_path) || timeout_remaining(client, expires) ||
        connect(client, (struct sockaddr *)&address, sizeof(address))) goto failure;
    size_t sent = 0;
    while (sent < (size_t)length) {
        if (timeout_remaining(client, expires)) goto failure;
        ssize_t count = send(client, message + sent, (size_t)length - sent, MSG_NOSIGNAL);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) goto failure;
        sent += (size_t)count;
    }
    char reply[4097];
    size_t received = 0;
    while (received < 4096) {
        if (timeout_remaining(client, expires)) goto failure;
        ssize_t count = recv(client, reply + received, 4096 - received, 0);
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) goto failure;
        if (!count) break;
        received += (size_t)count;
        char *newline = memchr(reply, '\n', received);
        if (newline) { received = (size_t)(newline - reply) + 1; break; }
    }
    int code;
    close(client); close(directory);
    if (reply_code(reply, received, &code)) { fputs("Invalid fork RPC exit-code reply\n", stderr); return 1; }
    return code & 255;
failure:
    perror("fork RPC"); close(client); close(directory); return 1;
}
