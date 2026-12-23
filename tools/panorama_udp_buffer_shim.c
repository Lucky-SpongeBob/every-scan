#define _GNU_SOURCE

#include <dlfcn.h>
#include <errno.h>
#include <stddef.h>
#include <string.h>
#include <sys/socket.h>

#define PANORAMA_UDP_RCVBUF_BYTES (4 * 1024 * 1024)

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

int setsockopt(
    int fd,
    int level,
    int option_name,
    const void *option_value,
    socklen_t option_len
)
{
    int requested;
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
        memcpy(&requested, option_value, sizeof(requested));
        if (
            requested > 0
            && requested < PANORAMA_UDP_RCVBUF_BYTES
            && is_udp_socket(fd)
        ) {
            int desired = PANORAMA_UDP_RCVBUF_BYTES;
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
