// Stream depth from every connected Orbbec device (SDK v1, e.g. DaBai DC1) and
// keep the latest frame of each on disk for other processes to read.
//
//   ob_depth_dump OUT_DIR [fps]
//
// For each device serial S it writes, atomically via rename:
//   OUT_DIR/S.raw   uint16 depth, row-major, values * scale = millimetres
//   OUT_DIR/S.json  {"w","h","scale","stamp_ms","index","fx","fy","cx","cy"}
// Only the depth sensor is opened; colour stays with the existing V4L2 service.
#include <libobsensor/h/Context.h>
#include <libobsensor/h/Device.h>
#include <libobsensor/h/Error.h>
#include <libobsensor/h/Frame.h>
#include <libobsensor/h/ObTypes.h>
#include <libobsensor/h/Pipeline.h>
#include <libobsensor/h/StreamProfile.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

#define MAXDEV 8

static void die(ob_error *e, const char *where) {
    if (!e) return;
    fprintf(stderr, "%s: %s(%s): %s\n", where, ob_error_function(e), ob_error_args(e), ob_error_message(e));
    ob_delete_error(e);
    exit(1);
}

static long long now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (long long)tv.tv_sec * 1000 + tv.tv_usec / 1000;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s OUT_DIR [fps]\n", argv[0]); return 2; }
    const char *out = argv[1];
    int fps = argc > 2 ? atoi(argv[2]) : 10;
    ob_error *e = NULL;
    ob_set_logger_severity(OB_LOG_SEVERITY_WARN, &e); die(e, "logger");
    ob_context *ctx = ob_create_context(&e); die(e, "context");
    ob_device_list *list = ob_query_device_list(ctx, &e); die(e, "query");
    uint32_t n = ob_device_list_device_count(list, &e); die(e, "count");
    if (n > MAXDEV) n = MAXDEV;
    ob_pipeline *pipe[MAXDEV];
    char serial[MAXDEV][64];
    float intr[MAXDEV][4];
    printf("devices: %u\n", n);
    for (uint32_t i = 0; i < n; i++) {
        ob_device *dev = ob_device_list_get_device(list, i, &e); die(e, "get_device");
        ob_device_info *info = ob_device_get_device_info(dev, &e); die(e, "info");
        snprintf(serial[i], sizeof serial[i], "%s", ob_device_info_serial_number(info, &e)); die(e, "serial");
        pipe[i] = ob_create_pipeline_with_device(dev, &e); die(e, "pipeline");
        ob_config *cfg = ob_create_config(&e); die(e, "config");
        ob_stream_profile_list *pl = ob_pipeline_get_stream_profile_list(pipe[i], OB_SENSOR_DEPTH, &e); die(e, "profiles");
        ob_stream_profile *p = ob_stream_profile_list_get_video_stream_profile(pl, 640, OB_HEIGHT_ANY, OB_FORMAT_Y16, 30, &e);
        if (e) { ob_delete_error(e); e = NULL; p = ob_stream_profile_list_get_profile(pl, OB_PROFILE_DEFAULT, &e); die(e, "default profile"); }
        ob_config_enable_stream(cfg, p, &e); die(e, "enable");
        ob_pipeline_start_with_config(pipe[i], cfg, &e); die(e, "start");
        ob_camera_param cp = ob_pipeline_get_camera_param(pipe[i], &e);
        if (e) { ob_delete_error(e); e = NULL; memset(&cp, 0, sizeof cp); }
        intr[i][0] = cp.depthIntrinsic.fx; intr[i][1] = cp.depthIntrinsic.fy;
        intr[i][2] = cp.depthIntrinsic.cx; intr[i][3] = cp.depthIntrinsic.cy;
        {
            char pp[512];
            snprintf(pp, sizeof pp, "%s/%s.param.json", out, serial[i]);
            FILE *pf = fopen(pp, "w");
            if (pf) {
                OBCameraIntrinsic di = cp.depthIntrinsic, ci = cp.rgbIntrinsic;
                OBCameraDistortion dd = cp.depthDistortion, cd = cp.rgbDistortion;
                fprintf(pf, "{\"depth\":{\"fx\":%f,\"fy\":%f,\"cx\":%f,\"cy\":%f,\"w\":%d,\"h\":%d,"
                            "\"k\":[%f,%f,%f,%f,%f,%f],\"p\":[%f,%f]},",
                        di.fx, di.fy, di.cx, di.cy, di.width, di.height, dd.k1, dd.k2, dd.k3, dd.k4, dd.k5, dd.k6, dd.p1, dd.p2);
                fprintf(pf, "\"rgb\":{\"fx\":%f,\"fy\":%f,\"cx\":%f,\"cy\":%f,\"w\":%d,\"h\":%d,"
                            "\"k\":[%f,%f,%f,%f,%f,%f],\"p\":[%f,%f]},",
                        ci.fx, ci.fy, ci.cx, ci.cy, ci.width, ci.height, cd.k1, cd.k2, cd.k3, cd.k4, cd.k5, cd.k6, cd.p1, cd.p2);
                fprintf(pf, "\"d2c_rot\":[");
                for (int k = 0; k < 9; k++) fprintf(pf, "%s%f", k ? "," : "", cp.transform.rot[k]);
                fprintf(pf, "],\"d2c_trans_mm\":[%f,%f,%f],\"mirrored\":%d}\n",
                        cp.transform.trans[0], cp.transform.trans[1], cp.transform.trans[2], (int)cp.isMirrored);
                fclose(pf);
            }
        }
        printf("started %s  fx=%.1f fy=%.1f cx=%.1f cy=%.1f\n", serial[i], intr[i][0], intr[i][1], intr[i][2], intr[i][3]);
        fflush(stdout);
    }
    long long period = 1000 / (fps > 0 ? fps : 10), last[MAXDEV] = {0}, seen[MAXDEV];
    for (uint32_t i = 0; i < n; i++) seen[i] = now_ms();
    char path[512], tmp[520];
    for (;;) {
        for (uint32_t i = 0; i < n; i++) {
            ob_frame *fs = ob_pipeline_wait_for_frameset(pipe[i], 50, &e); die(e, "wait");
            if (!fs) {
                // A camera that re-enumerates on USB never comes back to this
                // pipeline; exit so the wrapper restarts with a fresh device list.
                if (now_ms() - seen[i] > 3000) { fprintf(stderr, "stall %s, exiting\n", serial[i]); return 3; }
                continue;
            }
            seen[i] = now_ms();
            ob_frame *d = ob_frameset_depth_frame(fs, &e); die(e, "depth");
            long long t = now_ms();
            if (d && t - last[i] >= period) {
                last[i] = t;
                uint32_t w = ob_video_frame_width(d, &e), h = ob_video_frame_height(d, &e);
                float scale = ob_depth_frame_get_value_scale(d, &e);
                uint64_t idx = ob_frame_index(d, &e);
                void *data = ob_frame_data(d, &e); die(e, "data");
                snprintf(path, sizeof path, "%s/%s.raw", out, serial[i]);
                snprintf(tmp, sizeof tmp, "%s.tmp", path);
                FILE *f = fopen(tmp, "wb");
                if (f) { fwrite(data, 2, (size_t)w * h, f); fclose(f); rename(tmp, path); }
                snprintf(path, sizeof path, "%s/%s.json", out, serial[i]);
                snprintf(tmp, sizeof tmp, "%s.tmp", path);
                f = fopen(tmp, "w");
                if (f) {
                    fprintf(f, "{\"w\":%u,\"h\":%u,\"scale\":%f,\"stamp_ms\":%lld,\"index\":%llu,"
                               "\"fx\":%f,\"fy\":%f,\"cx\":%f,\"cy\":%f}\n",
                            w, h, scale, t, (unsigned long long)idx, intr[i][0], intr[i][1], intr[i][2], intr[i][3]);
                    fclose(f); rename(tmp, path);
                }
            }
            if (d) ob_delete_frame(d, &e);
            ob_delete_frame(fs, &e);
        }
    }
}
