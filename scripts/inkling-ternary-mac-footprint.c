#include <errno.h>
#include <inttypes.h>
#include <libproc.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s PID\n", argv[0]);
        return 2;
    }
    char *end = NULL;
    errno = 0;
    const long pid = strtol(argv[1], &end, 10);
    if (errno != 0 || end == argv[1] || *end != '\0' || pid < 1 || pid > INT_MAX) {
        fprintf(stderr, "expected a positive process ID\n");
        return 2;
    }

    struct rusage_info_v4 usage = {0};
    if (proc_pid_rusage((int)pid, RUSAGE_INFO_V4, (rusage_info_t *)&usage) != 0) {
        perror("proc_pid_rusage");
        return 1;
    }
    printf("{\"resident_bytes\":%" PRIu64 ",\"footprint_bytes\":%" PRIu64
           ",\"peak_footprint_bytes\":%" PRIu64 "}\n",
           usage.ri_resident_size, usage.ri_phys_footprint, usage.ri_lifetime_max_phys_footprint);
    return 0;
}
