// Copyright (c) 2024, Michael Boyle
// See LICENSE file for details: <https://github.com/moble/quaternion/blob/main/LICENSE>

#ifndef __MATH_MSVC_COMPATIBILITY_H__
#define __MATH_MSVC_COMPATIBILITY_H__

// MSVC only defines constants like M_PI if this is defined before math.h is included
#define _USE_MATH_DEFINES
#include <float.h>
#include <math.h>

#endif // __MATH_MSVC_COMPATIBILITY_H__
