// Objective-C ARC bridge for Apple Virtualization.framework (`VZVirtualMachine`).
// Compiled only on macOS when Cargo feature `microvm` is enabled.
// Boots a zero-NIC Linux microVM with:
//   - VZLinuxBootLoader (kernel + cmdline)
//   - Read-only ext4 rootfs (VZVirtioBlockDeviceConfiguration)
//   - Live workspace share via virtiofs (VZVirtioFileSystemDeviceConfiguration, tag "workspace")
//   - Virtio vsock (port 5000 exec RPC, port 5001 guest->host UDS egress proxy bridge)

#import <Foundation/Foundation.h>
#import <Virtualization/Virtualization.h>
#include <errno.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

static const long CAPY_VZ_MAX_PROXY_CONNS = 32;

static void write_err(char *buf, size_t len, NSString *msg) {
    if (!buf || len == 0) return;
    const char *utf8 = msg ? msg.UTF8String : "unknown Virtualization.framework error";
    snprintf(buf, len, "%s", utf8);
}

static NSString *path_from_cstr(const char *raw) {
    if (!raw || raw[0] == '\0') return nil;
    return [[NSFileManager defaultManager] stringWithFileSystemRepresentation:raw length:strlen(raw)];
}

static ssize_t read_retry(int fd, uint8_t *buf, size_t len) {
    ssize_t n;
    do {
        n = read(fd, buf, len);
    } while (n < 0 && errno == EINTR);
    return n;
}

static ssize_t write_retry(int fd, const uint8_t *buf, size_t len) {
    ssize_t n;
    do {
        n = write(fd, buf, len);
    } while (n < 0 && errno == EINTR);
    return n;
}

static void set_fd_io_timeout(int fd, int secs) {
    struct timeval tv;
    tv.tv_sec = secs;
    tv.tv_usec = 0;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static void pump_fd_bidirectional(int fd_a, int fd_b) {
    set_fd_io_timeout(fd_a, 120);
    set_fd_io_timeout(fd_b, 120);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
    dispatch_group_t grp = dispatch_group_create();

    dispatch_group_async(grp, q, ^{
        uint8_t buf[16384];
        ssize_t n;
        while ((n = read_retry(fd_a, buf, sizeof(buf))) > 0) {
            ssize_t off = 0;
            while (off < n) {
                ssize_t w = write_retry(fd_b, buf + off, (size_t)(n - off));
                if (w <= 0) goto done_ab;
                off += w;
            }
        }
    done_ab:
        shutdown(fd_b, SHUT_WR);
    });

    dispatch_group_async(grp, q, ^{
        uint8_t buf[16384];
        ssize_t n;
        while ((n = read_retry(fd_b, buf, sizeof(buf))) > 0) {
            ssize_t off = 0;
            while (off < n) {
                ssize_t w = write_retry(fd_a, buf + off, (size_t)(n - off));
                if (w <= 0) goto done_ba;
                off += w;
            }
        }
    done_ba:
        shutdown(fd_a, SHUT_RDWR);
    });

    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
}

@interface CapyVzProxyDelegate : NSObject <VZVirtioSocketListenerDelegate>
@property (nonatomic, copy) NSString *proxyUdsPath;
@property (nonatomic, strong) dispatch_semaphore_t connLimit;
@end

@implementation CapyVzProxyDelegate
- (instancetype)init {
    self = [super init];
    if (self) {
        _connLimit = dispatch_semaphore_create(CAPY_VZ_MAX_PROXY_CONNS);
    }
    return self;
}

- (BOOL)listener:(VZVirtioSocketListener *)listener
shouldAcceptNewConnection:(VZVirtioSocketConnection *)connection
fromSocketDevice:(VZVirtioSocketDevice *)socketDevice {
    (void)listener;
    (void)socketDevice;
    if (!self.proxyUdsPath || self.proxyUdsPath.length == 0 || !connection) {
        return NO;
    }
    if (dispatch_semaphore_wait(self.connLimit, DISPATCH_TIME_NOW) != 0) {
        return NO;
    }
    NSString *udsPath = self.proxyUdsPath;
    dispatch_semaphore_t limit = self.connLimit;
    // Retain `connection` strongly inside the block so ARC keeps the underlying
    // VZVirtioSocketConnection (and its fileDescriptor) alive until pumping finishes.
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        int vsock_fd = connection.fileDescriptor;
        int uds_fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (uds_fd >= 0 && vsock_fd >= 0) {
            struct sockaddr_un addr;
            memset(&addr, 0, sizeof(addr));
            addr.sun_family = AF_UNIX;
            const char *p = udsPath.fileSystemRepresentation;
            if (p && strlen(p) < sizeof(addr.sun_path)) {
                strncpy(addr.sun_path, p, sizeof(addr.sun_path) - 1);
                if (connect(uds_fd, (struct sockaddr *)&addr, sizeof(addr)) == 0) {
                    pump_fd_bidirectional(vsock_fd, uds_fd);
                }
            }
            close(uds_fd);
        } else if (uds_fd >= 0) {
            close(uds_fd);
        }
        [connection close];
        dispatch_semaphore_signal(limit);
    });
    return YES;
}
@end

@interface CapyVzHandle : NSObject
@property (nonatomic, strong) VZVirtualMachine *vm;
@property (nonatomic, strong) dispatch_queue_t queue;
@property (nonatomic, strong) CapyVzProxyDelegate *proxyDelegate;
@property (nonatomic, strong) VZVirtioSocketListener *proxyListener;
@end

@implementation CapyVzHandle
@end

// Retains a VZVirtioSocketConnection for the full duration of a host-initiated RPC call.
@interface CapyVzConn : NSObject
@property (nonatomic, strong) VZVirtioSocketConnection *conn;
@end

@implementation CapyVzConn
@end

@interface CapyVzTimeoutFlag : NSObject {
@public
    atomic_bool timedOut;
}
@end

@implementation CapyVzTimeoutFlag
- (instancetype)init {
    self = [super init];
    if (self) {
        atomic_init(&timedOut, false);
    }
    return self;
}
@end

int capy_vz_is_supported(void) {
    @autoreleasepool {
        return VZVirtualMachine.supported ? 1 : 0;
    }
}

void *capy_vz_boot(
    const char *kernel_path,
    const char *rootfs_path,
    const char *workspace_dir,
    const char *cmdline,
    uint32_t vcpus,
    uint64_t memory_bytes,
    const char *proxy_uds_path,
    uint32_t proxy_vsock_port,
    char *err_buf,
    size_t err_len
) {
    @autoreleasepool {
        if (!VZVirtualMachine.supported) {
            write_err(err_buf, err_len, @"Apple Virtualization.framework is not supported on this host");
            return NULL;
        }

        NSString *kernelNs = path_from_cstr(kernel_path);
        NSString *rootfsNs = path_from_cstr(rootfs_path);
        if (!kernelNs || !rootfsNs) {
            write_err(err_buf, err_len, @"null or invalid kernel/rootfs path");
            return NULL;
        }

        NSError *error = nil;
        VZVirtualMachineConfiguration *cfg = [[VZVirtualMachineConfiguration alloc] init];
        cfg.CPUCount = (NSUInteger)(vcpus > 0 ? vcpus : 2);
        cfg.memorySize = memory_bytes;

        NSURL *kernelURL = [NSURL fileURLWithPath:kernelNs];
        VZLinuxBootLoader *boot = [[VZLinuxBootLoader alloc] initWithKernelURL:kernelURL];
        if (cmdline && cmdline[0] != '\0') {
            NSString *cmdNs = [NSString stringWithUTF8String:cmdline];
            if (!cmdNs) {
                write_err(err_buf, err_len, @"non-UTF-8 kernel cmdline");
                return NULL;
            }
            boot.commandLine = cmdNs;
        }
        cfg.bootLoader = boot;

        // Read-only rootfs ext4 block device.
        NSURL *rootfsURL = [NSURL fileURLWithPath:rootfsNs];
        VZDiskImageStorageDeviceAttachment *rootfsAtt =
            [[VZDiskImageStorageDeviceAttachment alloc] initWithURL:rootfsURL
                                                           readOnly:YES
                                                              error:&error];
        if (!rootfsAtt) {
            write_err(err_buf, err_len, error.localizedDescription);
            return NULL;
        }
        VZVirtioBlockDeviceConfiguration *rootfsDev =
            [[VZVirtioBlockDeviceConfiguration alloc] initWithAttachment:rootfsAtt];
        cfg.storageDevices = @[ rootfsDev ];

        // Live zero-copy virtiofs mount of the host APFS clone workspace.
        if (workspace_dir && workspace_dir[0] != '\0') {
            NSString *wsNs = path_from_cstr(workspace_dir);
            if (!wsNs) {
                write_err(err_buf, err_len, @"invalid workspace path");
                return NULL;
            }
            NSURL *wsURL = [NSURL fileURLWithPath:wsNs];
            VZSharedDirectory *sharedDir = [[VZSharedDirectory alloc] initWithURL:wsURL readOnly:NO];
            VZSingleDirectoryShare *share = [[VZSingleDirectoryShare alloc] initWithDirectory:sharedDir];
            VZVirtioFileSystemDeviceConfiguration *fsDev =
                [[VZVirtioFileSystemDeviceConfiguration alloc] initWithTag:@"workspace"];
            fsDev.share = share;
            cfg.directorySharingDevices = @[ fsDev ];
        }

        // Virtio vsock + entropy; deliberately ZERO networkDevices (zero-NIC isolation).
        VZVirtioSocketDeviceConfiguration *vsockDev = [[VZVirtioSocketDeviceConfiguration alloc] init];
        cfg.socketDevices = @[ vsockDev ];
        cfg.entropyDevices = @[ [[VZVirtioEntropyDeviceConfiguration alloc] init] ];
        cfg.networkDevices = @[];

        if (![cfg validateWithError:&error]) {
            write_err(err_buf, err_len, error.localizedDescription);
            return NULL;
        }

        dispatch_queue_t queue = dispatch_queue_create("dev.capy.vz", DISPATCH_QUEUE_SERIAL);
        VZVirtualMachine *vm = [[VZVirtualMachine alloc] initWithConfiguration:cfg queue:queue];

        CapyVzHandle *handle = [[CapyVzHandle alloc] init];
        handle.vm = vm;
        handle.queue = queue;

        if (proxy_uds_path && proxy_uds_path[0] != '\0') {
            NSString *proxyNs = path_from_cstr(proxy_uds_path);
            if (!proxyNs) {
                write_err(err_buf, err_len, @"invalid proxy UDS path");
                return NULL;
            }
            CapyVzProxyDelegate *del = [[CapyVzProxyDelegate alloc] init];
            del.proxyUdsPath = proxyNs;
            VZVirtioSocketListener *listener = [[VZVirtioSocketListener alloc] init];
            listener.delegate = del;
            handle.proxyDelegate = del;
            handle.proxyListener = listener;
        }

        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        CapyVzTimeoutFlag *flag = [[CapyVzTimeoutFlag alloc] init];
        __block NSError *startErr = nil;
        dispatch_async(queue, ^{
            if (handle.proxyListener && vm.socketDevices.count > 0) {
                VZVirtioSocketDevice *dev = (VZVirtioSocketDevice *)vm.socketDevices[0];
                [dev setSocketListener:handle.proxyListener forPort:proxy_vsock_port];
            }
            [vm startWithCompletionHandler:^(NSError * _Nullable err) {
                if (atomic_exchange(&flag->timedOut, true)) {
                    // Caller already timed out: stop the VM immediately so it never leaks as a zombie.
                    if (!err && vm.canStop) {
                        [vm stopWithCompletionHandler:^(NSError * _Nullable stopErr) {
                            (void)stopErr;
                        }];
                    }
                    return;
                }
                startErr = err;
                dispatch_semaphore_signal(sem);
            }];
        });

        long waited = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 15 * NSEC_PER_SEC));
        if (waited != 0) {
            if (atomic_exchange(&flag->timedOut, true)) {
                // Completion handler claimed ownership right as our wait expired; wait for its
                // signal and tear down the started VM so nothing leaks.
                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                if (!startErr && vm.canStop) {
                    dispatch_async(queue, ^{
                        [vm stopWithCompletionHandler:^(NSError * _Nullable stopErr) {
                            (void)stopErr;
                        }];
                    });
                }
            }
            write_err(err_buf, err_len, @"timed out starting Apple Virtualization.framework VM");
            return NULL;
        }
        if (startErr) {
            NSString *msg = startErr.localizedDescription;
            if ([msg containsString:@"entitlement"] || startErr.code == 1) {
                msg = [NSString stringWithFormat:@"%@ (sign binary with scripts/codesign-macos-vm.sh for com.apple.security.virtualization)", msg];
            }
            write_err(err_buf, err_len, msg);
            return NULL;
        }

        return (void *)CFBridgingRetain(handle);
    }
}

void *capy_vz_connect_vsock(void *raw_handle, uint32_t port, char *err_buf, size_t err_len) {
    @autoreleasepool {
        if (!raw_handle) {
            write_err(err_buf, err_len, @"null VZ handle");
            return NULL;
        }
        CapyVzHandle *handle = (__bridge CapyVzHandle *)raw_handle;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        CapyVzTimeoutFlag *flag = [[CapyVzTimeoutFlag alloc] init];
        __block CapyVzConn *outConn = nil;
        __block NSError *connErr = nil;

        dispatch_async(handle.queue, ^{
            if (handle.vm.socketDevices.count == 0) {
                connErr = [NSError errorWithDomain:@"capy.vz"
                                              code:2
                                          userInfo:@{NSLocalizedDescriptionKey: @"no virtio socket device"}];
                dispatch_semaphore_signal(sem);
                return;
            }
            VZVirtioSocketDevice *dev = (VZVirtioSocketDevice *)handle.vm.socketDevices[0];
            [dev connectToPort:port completionHandler:^(VZVirtioSocketConnection * _Nullable conn, NSError * _Nullable err) {
                if (atomic_exchange(&flag->timedOut, true)) {
                    if (conn) {
                        [conn close];
                    }
                    return;
                }
                if (conn) {
                    CapyVzConn *box = [[CapyVzConn alloc] init];
                    box.conn = conn;
                    outConn = box;
                } else {
                    connErr = err;
                }
                dispatch_semaphore_signal(sem);
            }];
        });

        long waited = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC));
        if (waited != 0) {
            if (atomic_exchange(&flag->timedOut, true)) {
                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
                if (outConn && outConn.conn) {
                    [outConn.conn close];
                    outConn.conn = nil;
                }
            }
            write_err(err_buf, err_len, @"timed out connecting to guest vsock port");
            return NULL;
        }
        if (!outConn) {
            write_err(err_buf, err_len, connErr ? connErr.localizedDescription : @"vsock connect failed");
            return NULL;
        }
        return (void *)CFBridgingRetain(outConn);
    }
}

int capy_vz_conn_fd(void *raw_conn) {
    if (!raw_conn) return -1;
    CapyVzConn *box = (__bridge CapyVzConn *)raw_conn;
    return box.conn ? box.conn.fileDescriptor : -1;
}

void capy_vz_conn_close(void *raw_conn) {
    @autoreleasepool {
        if (!raw_conn) return;
        CapyVzConn *box = (CapyVzConn *)CFBridgingRelease(raw_conn);
        if (box.conn) {
            [box.conn close];
            box.conn = nil;
        }
    }
}

void capy_vz_stop(void *raw_handle) {
    @autoreleasepool {
        if (!raw_handle) return;
        CapyVzHandle *handle = (CapyVzHandle *)CFBridgingRelease(raw_handle);
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        dispatch_async(handle.queue, ^{
            if (handle.vm.canStop) {
                [handle.vm stopWithCompletionHandler:^(NSError * _Nullable err) {
                    (void)err;
                    dispatch_semaphore_signal(sem);
                }];
            } else {
                dispatch_semaphore_signal(sem);
            }
        });
        dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
    }
}
