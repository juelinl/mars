// https://github.com/FALCONN-LIB/FFHT

// The MIT License (MIT)

// Copyright (c) 2015 Alexandr Andoni, Piotr Indyk, Thijs Laarhoven,
// Ilya Razenshteyn, Ludwig Schmidt

// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:

// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.

// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#pragma once

// MARS keeps the float transforms of 2^6 to 2^11 points, the sizes its rotator uses
// (core/rabitq/rotator.hpp); the generated code for other sizes and the double transforms are
// removed (NOTICE.md).

void helper_float_6(float* buf);
void helper_float_7_recursive(float* buf, int depth);
void helper_float_7(float* buf);
void helper_float_8_recursive(float* buf, int depth);
void helper_float_8(float* buf);
void helper_float_9(float* buf);
void helper_float_10_recursive(float* buf, int depth);
void helper_float_10(float* buf);
void helper_float_11_recursive(float* buf, int depth);
void helper_float_11(float* buf);
