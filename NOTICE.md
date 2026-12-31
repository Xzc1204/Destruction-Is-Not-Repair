# Rights and provenance

Zicheng Xu and Yifan Zhang prepared this research software for *Destruction Is Not Repair*, accepted for publication in **Findings of AAMAS 2027**.

## Release contents

* The MIT license covers the authors' software, tests, configuration and software documentation.
* The paper is an author preprint. Its figures and text remain with their respective rights holders and are outside the software license. [Conference policy](https://warwick.ac.uk/fac/sci/dcs/aamas2027/guidelines-and-policies/findings/) specifies CC BY for the forthcoming publication. Cite the paper for scientific use.
* The CSV files contain scalar episode scores and experimental identifiers collected by the authors. The JSON files in `paper/` report study results. They contain no gameplay frames or action trajectories. Please cite the study when reporting these measurements.
* Obtain Atari games under appropriate licenses separately. No ROMs, model weights, replay buffers or environment packages are distributed here.
* The authors used OpenAI Codex for discussion and implementation of additional experimental controls, statistical analysis, manuscript editing and software preparation. Exact historical tool versions are unavailable.

## DreamerV3

The model interface targets [DreamerV3](https://github.com/danijar/dreamerv3/tree/e01491fad6434b2245a3b8ca201dd7faedcc458c). The following upstream notice applies to code adapted from DreamerV3.

Copyright (c) 2024 Danijar Hafner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
