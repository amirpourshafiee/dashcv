/* The header and a call or two from plain C. */
#include "dashsdk/dashsdk.h"
int c_can_use_it(void) {
  dashsdk_config c; dashsdk_context* x = 0;
  if (dashsdk_config_init(&c, sizeof c) != DASHSDK_OK || c.max_keypoints != 8192) return 0;
  c.max_keypoints = 100; if (dashsdk_context_new(&c, &x) != DASHSDK_OK || !x) return 0;
  dashsdk_context_free(x); return 1;
}
