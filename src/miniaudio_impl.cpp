// miniaudio implementation TU — kept separate so the (large) implementation
// compiles once and the engine headers stay fast to iterate on.
#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_ENCODING
#define MA_NO_DECODING
#define MA_NO_GENERATION
#include "miniaudio/miniaudio.h"
