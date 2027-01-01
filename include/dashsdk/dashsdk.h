/* DASH: finds the same points in two photos, on a CPU, without a neural network.
 *
 * This is the stable interface. Plain C, so that any compiler and language can use it. dashsdk.hpp wraps it for C++.
 *
 * Rules that hold for the whole of major version 0.x / 1.x, see docs/versioning.md:
 *  - Every function that can fail returns a dashsdk_status. No C++ exception ever leaves the library.
 *  - Objects are opaque. Whoever creates one frees it with the matching _free function, which accepts NULL.
 *  - Pointers returned by accessors belong to the object and are valid until it is freed.
 *  - One dashsdk_context may be used by one thread at a time. Different contexts may be used at the same time. Features and matches are
 *    read-only once made and may be shared between threads and contexts.
 *  - Pixel (0, 0) is the CENTRE of the top left pixel. (COLMAP puts its centre at (0.5, 0.5): add 0.5.)
 */
#ifndef DASHSDK_H
#define DASHSDK_H
#include <stddef.h>
#include <stdint.h>

#define DASHSDK_VERSION_MAJOR 1
#define DASHSDK_VERSION_MINOR 0
#define DASHSDK_VERSION_PATCH 1

#if defined(DASHSDK_STATIC)
#define DASHSDK_API
#elif defined(_WIN32)
#if defined(DASHSDK_BUILD)
#define DASHSDK_API __declspec(dllexport)
#else
#define DASHSDK_API __declspec(dllimport)
#endif
#else
#define DASHSDK_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum dashsdk_status {
  DASHSDK_OK = 0,
  DASHSDK_BAD_ARGUMENT = 1,    /* a null pointer or a number out of range */
  DASHSDK_BAD_IMAGE = 2,       /* smaller than 32 x 32, larger than 32768 on a side or 2^28 pixels, or a stride below the width */
  DASHSDK_BAD_MODEL = 3,       /* model data that is damaged or of an unknown version */
  DASHSDK_NO_MEMORY = 4,
  DASHSDK_UNSUPPORTED_CPU = 5, /* an x86-64 processor without AVX2 and FMA (before about 2013) */
  DASHSDK_INTERNAL = 6,
  DASHSDK_NEEDS_PHOTOS = 7,    /* grow looks at pixels: use dashsdk_match_images */
  DASHSDK_NO_GPU = 8           /* gpu is set, but there is no graphics chip that the library can use */
} dashsdk_status;

/* Set with dashsdk_config_init, then change what you need. New fields are only ever added at the end. */
typedef struct dashsdk_config {
  uint32_t struct_size;   /* set by dashsdk_config_init: do not change */
  int32_t max_keypoints;  /* strongest keypoints kept per photo; 0 keeps all. Default 8192 */
  float threshold;        /* least detector response. Default 0.004 */
  float ratio;            /* ratio test, used when consistent is 0 or leaves fewer than 8 matches. Default 0.8 */
  int32_t votes;          /* keypoints that vote for the rotation between two photos. Default 2048 */
  int32_t consistent;     /* 1: keep matches that agree with their neighbours (AdaLAM). 0: ratio test only. Default 1 */
  int32_t fast;           /* 1: approximate matching, about 15 to 30% less time per pair. Default 0 */
  int32_t saddles;        /* 1: fill up to max_keypoints with saddle points where blobs are too few. Default 0 */
  int32_t threads;        /* 0: one per processor core. Results do not depend on it. Default 0 */
  int32_t reserved;       /* must stay 0 */
  int32_t grow;           /* 1: places matches more exactly and finds up to 2000 more per photo by comparing pixels; a larger number sets that limit.
                             Use a pose estimator with a tight inlier threshold (1 pixel in PoseLib). Default 0 */
  int32_t gpu;            /* 1: finds and describes keypoints on the graphics chip (Apple devices, photos up to 4 million pixels; larger ones stay on the processor).
                             Matches differ a little from those of the processor. Default 0 */
  int32_t adaptive;       /* 1: less work for about the same accuracy: the pyramid halves the photo two levels sooner, and grow starts from what the first look
                             found out. Default 0 */
} dashsdk_config;

typedef struct dashsdk_image { /* 8-bit grayscale, not copied: must stay valid during the call */
  const uint8_t* data;
  int32_t width, height;
  int32_t stride; /* bytes from one row to the next; 0 means width */
} dashsdk_image;

typedef struct dashsdk_keypoint {
  float x, y;     /* pixels */
  float scale;    /* sigma of the blob, pixels */
  float angle;    /* radians: the rotation it was described at */
  float response; /* strength. Features come strongest first, blobs before saddles */
  int32_t kind;   /* 0 dark blob, 1 bright blob, 2 saddle. Only equal kinds are matched */
} dashsdk_keypoint;

typedef struct dashsdk_match {
  int32_t a, b; /* keypoint numbers in the first and the second photo. With grow, -1 where the point is not a keypoint: use dashsdk_matches_points */
  float ratio;  /* distance ratio: lower is more distinctive */
} dashsdk_match;

typedef struct dashsdk_point_pair { /* a match by place, in pixels. With grow, xb and yb can differ slightly from the keypoint's */
  float xa, ya, xb, yb;
  float ratio;    /* 1 for grown matches, which have no descriptors to compare */
  int32_t origin; /* 0 matched as usual, 2 grown */
} dashsdk_point_pair;

typedef struct dashsdk_context dashsdk_context;
typedef struct dashsdk_features dashsdk_features;
typedef struct dashsdk_matches dashsdk_matches;
typedef struct dashsdk_index dashsdk_index;

typedef struct dashsdk_place { /* a photo of an index that resembles the one asked about */
  int32_t photo; /* its number in the index */
  int32_t votes; /* keypoints whose nearest neighbour is in it */
} dashsdk_place;

#define DASHSDK_DESCRIPTOR_BYTES_MAX 248

/* "1.0.1" */
DASHSDK_API const char* dashsdk_version(void);
DASHSDK_API const char* dashsdk_status_text(dashsdk_status status);
/* What this machine uses, for support requests: version, processor architecture, matching code. Safe on any processor. */
DASHSDK_API const char* dashsdk_build_info(void);

/* struct_size: sizeof(dashsdk_config) as the caller was compiled. */
DASHSDK_API dashsdk_status dashsdk_config_init(dashsdk_config* config, size_t struct_size);
/* For devices without a graphics or neural chip: turns on fast, grow and adaptive, and sets votes to 1024, in a config that
 * dashsdk_config_init has filled. Match with dashsdk_match_images, and use a tight inlier threshold (1 pixel in PoseLib).
 * Passing the rotation saves about a quarter of the time, but let the library find it when the camera moves around an object: what a motion sensor tells is then not how far the picture is turned. */
DASHSDK_API dashsdk_status dashsdk_config_embedded(dashsdk_config* config);

/* config may be NULL for the defaults. */
DASHSDK_API dashsdk_status dashsdk_context_new(const dashsdk_config* config, dashsdk_context** out);
/* The same with your own model (scripts/export_model.py) in place of the built-in one. The data is copied. */
DASHSDK_API dashsdk_status dashsdk_context_new_with_model(const dashsdk_config* config, const void* model, size_t model_size, dashsdk_context** out);
DASHSDK_API void dashsdk_context_free(dashsdk_context* context);

/* Finds and describes the keypoints of one photo, to be matched with many others. rotation: how far the photo is turned relative to the photos it
 * will be matched with, in radians; 0 for upright photos. Keypoint numbers are the same for every rotation, and the same as in dashsdk_match_images. */
DASHSDK_API dashsdk_status dashsdk_extract(dashsdk_context* context, const dashsdk_image* image, float rotation, dashsdk_features** out);
/* The same, but every keypoint is described at an angle of its own, for photos turned by an unknown amount. For dashsdk_index; to match two such photos,
 * dashsdk_match_images is more accurate. */
DASHSDK_API dashsdk_status dashsdk_extract_any_rotation(dashsdk_context* context, const dashsdk_image* image, dashsdk_features** out);
/* Both must come from contexts with the same model. The context must not have grow set. */
DASHSDK_API dashsdk_status dashsdk_match_features(dashsdk_context* context, const dashsdk_features* a, const dashsdk_features* b, dashsdk_matches** out);

/* Matches two photos directly. rotation: NULL finds it (any angle); otherwise the angle of the second photo relative to the first, in radians.
 * features_a and features_b may be NULL; otherwise they receive the features, which the caller frees. */
DASHSDK_API dashsdk_status dashsdk_match_images(dashsdk_context* context, const dashsdk_image* a, const dashsdk_image* b, const float* rotation, dashsdk_matches** out,
                                                dashsdk_features** features_a, dashsdk_features** features_b);

DASHSDK_API size_t dashsdk_features_count(const dashsdk_features* features);
DASHSDK_API const dashsdk_keypoint* dashsdk_features_keypoints(const dashsdk_features* features);
/* count x descriptor_size signed bytes, row by row. */
DASHSDK_API const int8_t* dashsdk_features_descriptors(const dashsdk_features* features);
DASHSDK_API size_t dashsdk_features_descriptor_size(const dashsdk_features* features);
DASHSDK_API void dashsdk_features_free(dashsdk_features* features);

DASHSDK_API size_t dashsdk_matches_count(const dashsdk_matches* matches);
DASHSDK_API const dashsdk_match* dashsdk_matches_data(const dashsdk_matches* matches);
/* The same matches in the same order, as places. Always available. */
DASHSDK_API const dashsdk_point_pair* dashsdk_matches_points(const dashsdk_matches* matches);
/* Rotation of the second photo relative to the first, radians, and the share of votes for it (1 when it was given). */
DASHSDK_API float dashsdk_matches_rotation(const dashsdk_matches* matches);
DASHSDK_API float dashsdk_matches_rotation_support(const dashsdk_matches* matches);
DASHSDK_API void dashsdk_matches_free(dashsdk_matches* matches);

/* An index of many photos, to find the ones that show the same place. Photos are only ever added, and asking does not rebuild anything.
 * One thread may add at a time and none may ask meanwhile; any number may ask at the same time. */
DASHSDK_API dashsdk_status dashsdk_index_new(dashsdk_index** out);
DASHSDK_API void dashsdk_index_free(dashsdk_index* index);
/* Adds the `most` strongest features (0: all; 250 is enough to recognise a place) and gives the photo the next number, from 0. photo may be NULL. The features are copied.
 * All features of an index must come from the same model and the same extract function. */
DASHSDK_API dashsdk_status dashsdk_index_add(dashsdk_index* index, const dashsdk_features* features, int32_t most, int32_t* photo);
DASHSDK_API size_t dashsdk_index_count(const dashsdk_index* index); /* photos */
/* The photos most like this one, most votes first: each of the `voters` strongest features (0: all) votes for the photo with its nearest neighbour.
 * before: asks only photos with a lower number, for instance to leave out the last seconds of a video; -1 asks all. Writes up to `capacity` places and
 * sets *count to how many. A place is a suggestion: confirm it by matching the photos. */
DASHSDK_API dashsdk_status dashsdk_index_find(const dashsdk_index* index, const dashsdk_features* features, int32_t voters, int32_t before, dashsdk_place* places, size_t capacity, size_t* count);

#ifdef __cplusplus
}
#endif
#endif
