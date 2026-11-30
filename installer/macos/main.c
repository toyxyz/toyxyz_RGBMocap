/* Minimal bundle entry point.
 *
 * macOS notarization expects the bundle's main executable to be a Mach-O image
 * that can carry the hardened runtime; a shell script cannot. This only locates
 * Contents/Resources/launcher.sh, forwards arguments and execs /bin/sh so the
 * process keeps the bundle's identity.
 */
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char exe[4096];
    uint32_t size = sizeof(exe);
    if (_NSGetExecutablePath(exe, &size) != 0) {
        fprintf(stderr, "RGB Mo Cap: executable path too long\n");
        return 1;
    }

    char *slash = strrchr(exe, '/');
    if (slash == NULL) {
        fprintf(stderr, "RGB Mo Cap: cannot resolve bundle path\n");
        return 1;
    }
    *slash = '\0'; /* Contents/MacOS */

    char script[4096];
    int written = snprintf(script, sizeof(script), "%s/../Resources/launcher.sh", exe);
    if (written < 0 || (size_t)written >= sizeof(script)) {
        fprintf(stderr, "RGB Mo Cap: launcher path too long\n");
        return 1;
    }

    char **child = calloc((size_t)argc + 2, sizeof(char *));
    if (child == NULL) {
        fprintf(stderr, "RGB Mo Cap: out of memory\n");
        return 1;
    }
    child[0] = "/bin/sh";
    child[1] = script;
    for (int i = 1; i < argc; i++) {
        child[i + 1] = argv[i];
    }
    child[argc + 1] = NULL;

    execv("/bin/sh", child);
    perror("RGB Mo Cap: cannot start launcher");
    return 1;
}
