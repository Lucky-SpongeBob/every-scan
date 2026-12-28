#define _GNU_SOURCE

#include <dlfcn.h>
#include <errno.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>

#define PANORAMA_UDP_RCVBUF_DEFAULT_BYTES (512 * 1024)
#define PANORAMA_UDP_RCVBUF_MIN_BYTES (512 * 1024)
#define PANORAMA_UDP_RCVBUF_MAX_BYTES (4 * 1024 * 1024)

typedef int (*setsockopt_fn)(
    int,
    int,
    int,
    const void *,
    socklen_t
);

static setsockopt_fn resolve_setsockopt(void)
{
    static setsockopt_fn real_setsockopt;
    static int resolving;

    if (real_setsockopt != NULL) {
        return real_setsockopt;
    }
    if (resolving) {
        return NULL;
    }
    resolving = 1;
    real_setsockopt = (setsockopt_fn)dlsym(RTLD_NEXT, "setsockopt");
    resolving = 0;
    return real_setsockopt;
}

static int is_udp_socket(int fd)
{
    int socket_type = 0;
    socklen_t length = sizeof(socket_type);
    int saved_errno = errno;

    if (
        getsockopt(
            fd,
            SOL_SOCKET,
            SO_TYPE,
            &socket_type,
            &length
        ) == 0
    ) {
        errno = saved_errno;
        return socket_type == SOCK_DGRAM;
    }
    errno = saved_errno;
    return 0;
}

static size_t panorama_udp_rcvbuf_bytes(void)
{
    const char *raw = getenv("PANORAMA_UDP_RCVBUF_BYTES");
    char *end = NULL;
    unsigned long long requested;

    if (raw == NULL || *raw == '\0') {
        return PANORAMA_UDP_RCVBUF_DEFAULT_BYTES;
    }
    errno = 0;
    requested = strtoull(raw, &end, 10);
    if (
        errno != 0
        || end == raw
        || *end != '\0'
        || requested < PANORAMA_UDP_RCVBUF_MIN_BYTES
        || requested > PANORAMA_UDP_RCVBUF_MAX_BYTES
    ) {
        return PANORAMA_UDP_RCVBUF_DEFAULT_BYTES;
    }
    return (size_t)requested;
}

int setsockopt(
    int fd,
    int level,
    int option_name,
    const void *option_value,
    socklen_t option_len
)
{
    int requested;
    size_t target_rcvbuf;
    setsockopt_fn real_setsockopt = resolve_setsockopt();

    if (real_setsockopt == NULL) {
        errno = ENOSYS;
        return -1;
    }
    if (
        level == SOL_SOCKET
        && option_name == SO_RCVBUF
        && option_value != NULL
        && option_len >= sizeof(requested)
    ) {
        target_rcvbuf = panorama_udp_rcvbuf_bytes();
        memcpy(&requested, option_value, sizeof(requested));
        if (
            requested > 0
            && requested < (int)target_rcvbuf
            && is_udp_socket(fd)
        ) {
            int desired = (int)target_rcvbuf;
            return real_setsockopt(
                fd,
                level,
                option_name,
                &desired,
                sizeof(desired)
            );
        }
    }
    return real_setsockopt(
        fd,
        level,
        option_name,
        option_value,
        option_len
    );
}
