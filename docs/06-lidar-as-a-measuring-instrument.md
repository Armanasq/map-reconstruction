# 6. LiDAR as a measuring instrument

Every LiDAR return in this course comes from one Hesai QT64 carried by hand through Keble College. The manual lists a few properties, such as 2 cm precision, first and last returns, and 0.6° between firings. The recording keeps some of what the sensor did and quietly drops the rest. This chapter reads the manual, then reads 342 raw sweeps of Keble College 04, and compares them point by point.

One of the six checks failed: the rings are close to the elevations printed in the manual, but not within the tolerance set before the run. Another passed for a while with a bug in it, which inflated the measured range noise by a third. Both are recorded below.

| What the manual says | What the recording shows | Where |
|---|---|---|
| 64 channels from −52.121° to +52.133° | the same order; each channel up to 0.48° lower than the design value (F1, failed) | 6.2 |
| 0.6° between firings, 600 per turn at 10 Hz | 0.6000° on every ring, never more than 600 (F2) | 6.2 |
| channel $n$ fires $\Delta t(n)$ after the round starts | the timestamps carry those offsets to within 0.22 µs (F3) | 6.9 |
| dual return, first and last | the earlier-stamped echo is the nearer in all 424,017 differing pairs (F4) | 6.4 |
| range precision 2 cm (typical, 1σ) | 1.2 cm on surveyed planar patches at 2–10 m (N1) | 6.8 |

The manual quoted throughout is the QT64 user manual, editions Q01-en-220410 and Q01-en-241210. On everything used here the two agree.

## 6.1 Time-of-flight ranging

A pulsed LiDAR measures the time $\tau$ between sending a short pulse of light and detecting its echo. The range is $r = c\tau/2$, where $c = 299{,}792{,}458$ m/s. One centimetre of range is 66.7 ps of round trip. A sensor reaches that by estimating the arrival time from the shape of the returned pulse: it thresholds it, fits it or correlates it with the outgoing one, and the precision depends on how much light came back. The QT64 works at 885 nm, invisible and inside the band where silicon detectors work.

A continuous-wave LiDAR modulates the light instead and measures the phase of the modulation in the echo (AMCW) or the beat frequency between a chirped outgoing signal and its echo (FMCW). Phase repeats, so AMCW ranges are ambiguous beyond half a modulation wavelength. FMCW also measures radial velocity from the Doppler shift. Both are common in other sensors, but the QT64 is pulsed.

## 6.2 Scanning architectures

The QT64 is a spinning multi-beam sensor. Sixty-four lasers sit in a column, each at its own elevation, and the column turns ten times a second. Every 0.6° of rotation all 64 fire once. The manual calls that a round of firing, and there are 600 rounds per turn. The beam pattern is a set of 64 cones, one per channel, each sampled every 0.6° in azimuth.

The channels are not evenly spaced. Near the horizon they are 1.45° apart, and at the top and bottom 2.3°. At 20 m, 1.45° is 51 cm between neighbouring rings, so a railing 30 cm tall can fall between two rings and appear in no sweep at all. Moving the sensor fills those gaps over time, which is one reason a hand-held map is denser than any single sweep.

Solid-state designs replace the spinning column with a MEMS mirror, an optical phased array or a flash that lights the whole field at once. Their patterns differ: some repeat, some draw rosettes that cover the field more fully the longer you integrate. None is used in this course.

### What the rings really are

The first check (F1) asked whether ring $r$ of the recording is channel $r+1$ of the manual's table, at its design elevation within 0.3°. The order is right, but the elevations are not. Figure 6.1 shows the median elevation of each ring, $\operatorname{atan2}(z, \sqrt{x^2+y^2})$ in the sensor frame, minus the design value.

<figure class="plate">
<!-- generated:fig6-1-chart -->
<svg class="chart" viewBox="0 0 640 402" role="img" aria-labelledby="f61t f61d">
<title id="f61t">Per channel: measured elevation minus the manual's design value, and the share of firings with no point</title>
<desc id="f61d">Top panel: the difference falls smoothly from about minus 0.45 degrees for the bottom channels to near zero and slightly above for the top channels. Bottom panel: the share of firings without a point is about 11 % for the three lowest channels, near zero from channel 8 to 22, and rises steadily to about 69 % for the top channel. Values in the table below.</desc>
<line class="grid" x1="56" x2="620" y1="26.7" y2="26.7"/><text class="tick" x="50" y="30.7" text-anchor="end">+0.1°</text>
<line class="grid" x1="56" x2="620" y1="48.1" y2="48.1"/><text class="tick" x="50" y="52.1" text-anchor="end">0°</text>
<line class="grid" x1="56" x2="620" y1="69.6" y2="69.6"/><text class="tick" x="50" y="73.6" text-anchor="end">−0.1°</text>
<line class="grid" x1="56" x2="620" y1="91.0" y2="91.0"/><text class="tick" x="50" y="95.0" text-anchor="end">−0.2°</text>
<line class="grid" x1="56" x2="620" y1="112.4" y2="112.4"/><text class="tick" x="50" y="116.4" text-anchor="end">−0.3°</text>
<line class="grid" x1="56" x2="620" y1="133.9" y2="133.9"/><text class="tick" x="50" y="137.9" text-anchor="end">−0.4°</text>
<line class="grid" x1="56" x2="620" y1="155.3" y2="155.3"/><text class="tick" x="50" y="159.3" text-anchor="end">−0.5°</text>
<text class="lab" x="56" y="12">elevation minus design value</text>
<circle class="dot s1" cx="60.4" cy="132.1" r="3.5"><title>channel 1: -0.392°</title></circle>
<circle class="dot s1" cx="69.2" cy="140.3" r="3.5"><title>channel 2: -0.430°</title></circle>
<circle class="dot s1" cx="78.0" cy="150.8" r="3.5"><title>channel 3: -0.479°</title></circle>
<circle class="dot s1" cx="86.8" cy="148.9" r="3.5"><title>channel 4: -0.470°</title></circle>
<circle class="dot s1" cx="95.7" cy="145.0" r="3.5"><title>channel 5: -0.452°</title></circle>
<circle class="dot s1" cx="104.5" cy="139.6" r="3.5"><title>channel 6: -0.427°</title></circle>
<circle class="dot s1" cx="113.3" cy="133.6" r="3.5"><title>channel 7: -0.399°</title></circle>
<circle class="dot s1" cx="122.1" cy="131.7" r="3.5"><title>channel 8: -0.390°</title></circle>
<circle class="dot s1" cx="130.9" cy="127.2" r="3.5"><title>channel 9: -0.369°</title></circle>
<circle class="dot s1" cx="139.7" cy="126.1" r="3.5"><title>channel 10: -0.364°</title></circle>
<circle class="dot s1" cx="148.5" cy="122.7" r="3.5"><title>channel 11: -0.348°</title></circle>
<circle class="dot s1" cx="157.3" cy="121.0" r="3.5"><title>channel 12: -0.340°</title></circle>
<circle class="dot s1" cx="166.2" cy="119.1" r="3.5"><title>channel 13: -0.331°</title></circle>
<circle class="dot s1" cx="175.0" cy="116.5" r="3.5"><title>channel 14: -0.319°</title></circle>
<circle class="dot s1" cx="183.8" cy="113.9" r="3.5"><title>channel 15: -0.307°</title></circle>
<circle class="dot s1" cx="192.6" cy="112.4" r="3.5"><title>channel 16: -0.300°</title></circle>
<circle class="dot s1" cx="201.4" cy="127.2" r="3.5"><title>channel 17: -0.369°</title></circle>
<circle class="dot s1" cx="210.2" cy="123.4" r="3.5"><title>channel 18: -0.351°</title></circle>
<circle class="dot s1" cx="219.0" cy="118.6" r="3.5"><title>channel 19: -0.329°</title></circle>
<circle class="dot s1" cx="227.8" cy="116.1" r="3.5"><title>channel 20: -0.317°</title></circle>
<circle class="dot s1" cx="236.7" cy="115.0" r="3.5"><title>channel 21: -0.312°</title></circle>
<circle class="dot s1" cx="245.5" cy="112.2" r="3.5"><title>channel 22: -0.299°</title></circle>
<circle class="dot s1" cx="254.3" cy="110.3" r="3.5"><title>channel 23: -0.290°</title></circle>
<circle class="dot s1" cx="263.1" cy="110.3" r="3.5"><title>channel 24: -0.290°</title></circle>
<circle class="dot s1" cx="271.9" cy="106.6" r="3.5"><title>channel 25: -0.273°</title></circle>
<circle class="dot s1" cx="280.7" cy="102.8" r="3.5"><title>channel 26: -0.255°</title></circle>
<circle class="dot s1" cx="289.5" cy="101.5" r="3.5"><title>channel 27: -0.249°</title></circle>
<circle class="dot s1" cx="298.3" cy="98.1" r="3.5"><title>channel 28: -0.233°</title></circle>
<circle class="dot s1" cx="307.2" cy="96.1" r="3.5"><title>channel 29: -0.224°</title></circle>
<circle class="dot s1" cx="316.0" cy="92.3" r="3.5"><title>channel 30: -0.206°</title></circle>
<circle class="dot s1" cx="324.8" cy="89.5" r="3.5"><title>channel 31: -0.193°</title></circle>
<circle class="dot s1" cx="333.6" cy="87.6" r="3.5"><title>channel 32: -0.184°</title></circle>
<circle class="dot s1" cx="342.4" cy="78.4" r="3.5"><title>channel 33: -0.141°</title></circle>
<circle class="dot s1" cx="351.2" cy="75.8" r="3.5"><title>channel 34: -0.129°</title></circle>
<circle class="dot s1" cx="360.0" cy="73.0" r="3.5"><title>channel 35: -0.116°</title></circle>
<circle class="dot s1" cx="368.8" cy="72.4" r="3.5"><title>channel 36: -0.113°</title></circle>
<circle class="dot s1" cx="377.7" cy="66.8" r="3.5"><title>channel 37: -0.087°</title></circle>
<circle class="dot s1" cx="386.5" cy="65.1" r="3.5"><title>channel 38: -0.079°</title></circle>
<circle class="dot s1" cx="395.3" cy="66.1" r="3.5"><title>channel 39: -0.084°</title></circle>
<circle class="dot s1" cx="404.1" cy="64.4" r="3.5"><title>channel 40: -0.076°</title></circle>
<circle class="dot s1" cx="412.9" cy="61.0" r="3.5"><title>channel 41: -0.060°</title></circle>
<circle class="dot s1" cx="421.7" cy="56.9" r="3.5"><title>channel 42: -0.041°</title></circle>
<circle class="dot s1" cx="430.5" cy="58.9" r="3.5"><title>channel 43: -0.050°</title></circle>
<circle class="dot s1" cx="439.3" cy="55.4" r="3.5"><title>channel 44: -0.034°</title></circle>
<circle class="dot s1" cx="448.2" cy="52.9" r="3.5"><title>channel 45: -0.022°</title></circle>
<circle class="dot s1" cx="457.0" cy="51.6" r="3.5"><title>channel 46: -0.016°</title></circle>
<circle class="dot s1" cx="465.8" cy="49.6" r="3.5"><title>channel 47: -0.007°</title></circle>
<circle class="dot s1" cx="474.6" cy="49.9" r="3.5"><title>channel 48: -0.008°</title></circle>
<circle class="dot s1" cx="483.4" cy="51.8" r="3.5"><title>channel 49: -0.017°</title></circle>
<circle class="dot s1" cx="492.2" cy="49.2" r="3.5"><title>channel 50: -0.005°</title></circle>
<circle class="dot s1" cx="501.0" cy="48.1" r="3.5"><title>channel 51: +0.000°</title></circle>
<circle class="dot s1" cx="509.8" cy="46.4" r="3.5"><title>channel 52: +0.008°</title></circle>
<circle class="dot s1" cx="518.7" cy="43.9" r="3.5"><title>channel 53: +0.020°</title></circle>
<circle class="dot s1" cx="527.5" cy="41.3" r="3.5"><title>channel 54: +0.032°</title></circle>
<circle class="dot s1" cx="536.3" cy="40.6" r="3.5"><title>channel 55: +0.035°</title></circle>
<circle class="dot s1" cx="545.1" cy="38.3" r="3.5"><title>channel 56: +0.046°</title></circle>
<circle class="dot s1" cx="553.9" cy="35.7" r="3.5"><title>channel 57: +0.058°</title></circle>
<circle class="dot s1" cx="562.7" cy="36.1" r="3.5"><title>channel 58: +0.056°</title></circle>
<circle class="dot s1" cx="571.5" cy="33.8" r="3.5"><title>channel 59: +0.067°</title></circle>
<circle class="dot s1" cx="580.3" cy="32.5" r="3.5"><title>channel 60: +0.073°</title></circle>
<circle class="dot s1" cx="589.2" cy="34.6" r="3.5"><title>channel 61: +0.063°</title></circle>
<circle class="dot s1" cx="598.0" cy="35.5" r="3.5"><title>channel 62: +0.059°</title></circle>
<circle class="dot s1" cx="606.8" cy="40.9" r="3.5"><title>channel 63: +0.034°</title></circle>
<circle class="dot s1" cx="615.6" cy="55.4" r="3.5"><title>channel 64: -0.034°</title></circle>
<line class="grid" x1="56" x2="620" y1="362.0" y2="362.0"/><text class="tick" x="50" y="366.0" text-anchor="end">0 %</text>
<line class="grid" x1="56" x2="620" y1="324.5" y2="324.5"/><text class="tick" x="50" y="328.5" text-anchor="end">25 %</text>
<line class="grid" x1="56" x2="620" y1="287.0" y2="287.0"/><text class="tick" x="50" y="291.0" text-anchor="end">50 %</text>
<line class="grid" x1="56" x2="620" y1="249.5" y2="249.5"/><text class="tick" x="50" y="253.5" text-anchor="end">75 %</text>
<line class="grid" x1="56" x2="620" y1="212.0" y2="212.0"/><text class="tick" x="50" y="216.0" text-anchor="end">100 %</text>
<text class="lab" x="56" y="206">firings with no point</text>
<rect class="bar s2" x="57.0" y="345.2" width="6.8" height="16.8"><title>channel 1: 11.2 %</title></rect>
<rect class="bar s2" x="65.8" y="345.1" width="6.8" height="16.9"><title>channel 2: 11.3 %</title></rect>
<rect class="bar s2" x="74.6" y="349.4" width="6.8" height="12.6"><title>channel 3: 8.4 %</title></rect>
<rect class="bar s2" x="83.4" y="358.5" width="6.8" height="3.5"><title>channel 4: 2.3 %</title></rect>
<rect class="bar s2" x="92.2" y="360.5" width="6.8" height="1.5"><title>channel 5: 1.0 %</title></rect>
<rect class="bar s2" x="101.1" y="360.9" width="6.8" height="1.1"><title>channel 6: 0.8 %</title></rect>
<rect class="bar s2" x="109.9" y="358.1" width="6.8" height="3.9"><title>channel 7: 2.6 %</title></rect>
<rect class="bar s2" x="118.7" y="361.4" width="6.8" height="0.6"><title>channel 8: 0.4 %</title></rect>
<rect class="bar s2" x="127.5" y="361.6" width="6.8" height="0.4"><title>channel 9: 0.2 %</title></rect>
<rect class="bar s2" x="136.3" y="361.8" width="6.8" height="0.2"><title>channel 10: 0.2 %</title></rect>
<rect class="bar s2" x="145.1" y="361.8" width="6.8" height="0.2"><title>channel 11: 0.1 %</title></rect>
<rect class="bar s2" x="153.9" y="361.8" width="6.8" height="0.2"><title>channel 12: 0.1 %</title></rect>
<rect class="bar s2" x="162.8" y="361.8" width="6.8" height="0.2"><title>channel 13: 0.1 %</title></rect>
<rect class="bar s2" x="171.6" y="361.9" width="6.8" height="0.1"><title>channel 14: 0.1 %</title></rect>
<rect class="bar s2" x="180.4" y="361.9" width="6.8" height="0.1"><title>channel 15: 0.1 %</title></rect>
<rect class="bar s2" x="189.2" y="361.9" width="6.8" height="0.1"><title>channel 16: 0.1 %</title></rect>
<rect class="bar s2" x="198.0" y="361.8" width="6.8" height="0.2"><title>channel 17: 0.1 %</title></rect>
<rect class="bar s2" x="206.8" y="361.7" width="6.8" height="0.3"><title>channel 18: 0.2 %</title></rect>
<rect class="bar s2" x="215.6" y="361.6" width="6.8" height="0.4"><title>channel 19: 0.3 %</title></rect>
<rect class="bar s2" x="224.4" y="361.3" width="6.8" height="0.7"><title>channel 20: 0.5 %</title></rect>
<rect class="bar s2" x="233.2" y="360.9" width="6.8" height="1.1"><title>channel 21: 0.8 %</title></rect>
<rect class="bar s2" x="242.1" y="360.0" width="6.8" height="2.0"><title>channel 22: 1.4 %</title></rect>
<rect class="bar s2" x="250.9" y="357.6" width="6.8" height="4.4"><title>channel 23: 2.9 %</title></rect>
<rect class="bar s2" x="259.7" y="354.4" width="6.8" height="7.6"><title>channel 24: 5.0 %</title></rect>
<rect class="bar s2" x="268.5" y="352.0" width="6.8" height="10.0"><title>channel 25: 6.7 %</title></rect>
<rect class="bar s2" x="277.3" y="347.8" width="6.8" height="14.2"><title>channel 26: 9.5 %</title></rect>
<rect class="bar s2" x="286.1" y="342.3" width="6.8" height="19.7"><title>channel 27: 13.1 %</title></rect>
<rect class="bar s2" x="294.9" y="338.5" width="6.8" height="23.5"><title>channel 28: 15.7 %</title></rect>
<rect class="bar s2" x="303.8" y="335.5" width="6.8" height="26.5"><title>channel 29: 17.7 %</title></rect>
<rect class="bar s2" x="312.6" y="332.3" width="6.8" height="29.7"><title>channel 30: 19.8 %</title></rect>
<rect class="bar s2" x="321.4" y="329.9" width="6.8" height="32.1"><title>channel 31: 21.4 %</title></rect>
<rect class="bar s2" x="330.2" y="328.4" width="6.8" height="33.6"><title>channel 32: 22.4 %</title></rect>
<rect class="bar s2" x="339.0" y="326.9" width="6.8" height="35.1"><title>channel 33: 23.4 %</title></rect>
<rect class="bar s2" x="347.8" y="327.0" width="6.8" height="35.0"><title>channel 34: 23.3 %</title></rect>
<rect class="bar s2" x="356.6" y="326.2" width="6.8" height="35.8"><title>channel 35: 23.8 %</title></rect>
<rect class="bar s2" x="365.4" y="325.9" width="6.8" height="36.1"><title>channel 36: 24.1 %</title></rect>
<rect class="bar s2" x="374.2" y="327.2" width="6.8" height="34.8"><title>channel 37: 23.2 %</title></rect>
<rect class="bar s2" x="383.1" y="326.5" width="6.8" height="35.5"><title>channel 38: 23.7 %</title></rect>
<rect class="bar s2" x="391.9" y="322.7" width="6.8" height="39.3"><title>channel 39: 26.2 %</title></rect>
<rect class="bar s2" x="400.7" y="320.8" width="6.8" height="41.2"><title>channel 40: 27.5 %</title></rect>
<rect class="bar s2" x="409.5" y="320.6" width="6.8" height="41.4"><title>channel 41: 27.6 %</title></rect>
<rect class="bar s2" x="418.3" y="317.7" width="6.8" height="44.3"><title>channel 42: 29.6 %</title></rect>
<rect class="bar s2" x="427.1" y="313.8" width="6.8" height="48.2"><title>channel 43: 32.1 %</title></rect>
<rect class="bar s2" x="435.9" y="311.2" width="6.8" height="50.8"><title>channel 44: 33.8 %</title></rect>
<rect class="bar s2" x="444.8" y="308.5" width="6.8" height="53.5"><title>channel 45: 35.7 %</title></rect>
<rect class="bar s2" x="453.6" y="305.6" width="6.8" height="56.4"><title>channel 46: 37.6 %</title></rect>
<rect class="bar s2" x="462.4" y="302.4" width="6.8" height="59.6"><title>channel 47: 39.7 %</title></rect>
<rect class="bar s2" x="471.2" y="298.8" width="6.8" height="63.2"><title>channel 48: 42.1 %</title></rect>
<rect class="bar s2" x="480.0" y="294.2" width="6.8" height="67.8"><title>channel 49: 45.2 %</title></rect>
<rect class="bar s2" x="488.8" y="292.5" width="6.8" height="69.5"><title>channel 50: 46.3 %</title></rect>
<rect class="bar s2" x="497.6" y="288.6" width="6.8" height="73.4"><title>channel 51: 48.9 %</title></rect>
<rect class="bar s2" x="506.4" y="286.2" width="6.8" height="75.8"><title>channel 52: 50.5 %</title></rect>
<rect class="bar s2" x="515.2" y="284.8" width="6.8" height="77.2"><title>channel 53: 51.5 %</title></rect>
<rect class="bar s2" x="524.1" y="282.5" width="6.8" height="79.5"><title>channel 54: 53.0 %</title></rect>
<rect class="bar s2" x="532.9" y="279.4" width="6.8" height="82.6"><title>channel 55: 55.0 %</title></rect>
<rect class="bar s2" x="541.7" y="277.3" width="6.8" height="84.7"><title>channel 56: 56.5 %</title></rect>
<rect class="bar s2" x="550.5" y="275.7" width="6.8" height="86.3"><title>channel 57: 57.6 %</title></rect>
<rect class="bar s2" x="559.3" y="273.6" width="6.8" height="88.4"><title>channel 58: 58.9 %</title></rect>
<rect class="bar s2" x="568.1" y="271.2" width="6.8" height="90.8"><title>channel 59: 60.5 %</title></rect>
<rect class="bar s2" x="576.9" y="269.2" width="6.8" height="92.8"><title>channel 60: 61.9 %</title></rect>
<rect class="bar s2" x="585.8" y="266.9" width="6.8" height="95.1"><title>channel 61: 63.4 %</title></rect>
<rect class="bar s2" x="594.6" y="264.4" width="6.8" height="97.6"><title>channel 62: 65.1 %</title></rect>
<rect class="bar s2" x="603.4" y="261.6" width="6.8" height="100.4"><title>channel 63: 66.9 %</title></rect>
<rect class="bar s2" x="612.2" y="258.6" width="6.8" height="103.4"><title>channel 64: 68.9 %</title></rect>
<text class="tick" x="60.4" y="378.0" text-anchor="middle">1</text>
<text class="tick" x="192.6" y="378.0" text-anchor="middle">16</text>
<text class="tick" x="333.6" y="378.0" text-anchor="middle">32</text>
<text class="tick" x="474.6" y="378.0" text-anchor="middle">48</text>
<text class="tick" x="615.6" y="378.0" text-anchor="middle">64</text>
<text class="tick" x="338.0" y="398" text-anchor="middle">channel, 1 at the bottom (−52°) to 64 at the top (+52°)</text>
</svg>
<!-- /generated:fig6-1-chart -->
<figcaption><b>Figure 6.1.</b> Top: each channel's measured elevation minus the manual's design value. Bottom: the share of its 600 firings per sweep that left no point in the recording. 342 sweeps, every twentieth of Keble College 04. Code: <code>labs/ch06/firing.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig6-1-table -->
<details><summary>All 64 channels</summary>

| Channel | design elevation (°) | measured (°) | difference (°) | firing offset, manual (µs) | measured (µs) | firings with no point |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | −52.121 | −52.513 | −0.392 | 0.00 | 0.00 | 11.2 % |
| 2 | −49.785 | −50.215 | −0.430 | 2.06 | 1.91 | 11.3 % |
| 3 | −47.577 | −48.056 | −0.479 | 4.12 | 4.05 | 8.4 % |
| 4 | −45.477 | −45.947 | −0.470 | 6.18 | 5.96 | 2.3 % |
| 5 | −43.465 | −43.917 | −0.452 | 8.23 | 8.11 | 1.0 % |
| 6 | −41.528 | −41.955 | −0.427 | 10.29 | 10.25 | 0.8 % |
| 7 | −39.653 | −40.052 | −0.399 | 12.35 | 12.16 | 2.6 % |
| 8 | −37.831 | −38.221 | −0.390 | 14.40 | 14.31 | 0.4 % |
| 9 | −36.055 | −36.424 | −0.369 | 16.85 | 16.69 | 0.2 % |
| 10 | −34.320 | −34.684 | −0.364 | 18.91 | 18.84 | 0.2 % |
| 11 | −32.619 | −32.967 | −0.348 | 20.97 | 20.98 | 0.1 % |
| 12 | −30.950 | −31.290 | −0.340 | 23.03 | 22.89 | 0.1 % |
| 13 | −29.308 | −29.639 | −0.331 | 25.08 | 25.03 | 0.1 % |
| 14 | −27.690 | −28.009 | −0.319 | 27.14 | 26.94 | 0.1 % |
| 15 | −26.094 | −26.401 | −0.307 | 29.19 | 29.09 | 0.1 % |
| 16 | −24.517 | −24.817 | −0.300 | 31.25 | 31.23 | 0.1 % |
| 17 | −22.964 | −23.333 | −0.369 | 34.30 | 34.09 | 0.1 % |
| 18 | −21.420 | −21.771 | −0.351 | 36.36 | 36.24 | 0.2 % |
| 19 | −19.889 | −20.218 | −0.329 | 38.42 | 38.39 | 0.3 % |
| 20 | −18.372 | −18.689 | −0.317 | 40.47 | 40.29 | 0.5 % |
| 21 | −16.865 | −17.177 | −0.312 | 42.53 | 42.44 | 0.8 % |
| 22 | −15.368 | −15.667 | −0.299 | 44.59 | 44.58 | 1.4 % |
| 23 | −13.880 | −14.170 | −0.290 | 46.64 | 46.49 | 2.9 % |
| 24 | −12.399 | −12.689 | −0.290 | 48.70 | 48.64 | 5.0 % |
| 25 | −10.925 | −11.198 | −0.273 | 51.14 | 51.02 | 6.7 % |
| 26 | −9.457 | −9.712 | −0.255 | 53.21 | 53.17 | 9.5 % |
| 27 | −7.994 | −8.243 | −0.249 | 55.27 | 55.07 | 13.1 % |
| 28 | −6.535 | −6.768 | −0.233 | 57.32 | 57.22 | 15.7 % |
| 29 | −5.079 | −5.303 | −0.224 | 59.38 | 59.37 | 17.7 % |
| 30 | −3.626 | −3.832 | −0.206 | 61.43 | 61.27 | 19.8 % |
| 31 | −2.175 | −2.368 | −0.193 | 63.49 | 63.42 | 21.4 % |
| 32 | −0.725 | −0.909 | −0.184 | 65.55 | 65.33 | 22.4 % |
| 33 | 0.725 | 0.584 | −0.141 | 68.59 | 68.43 | 23.4 % |
| 34 | 2.175 | 2.046 | −0.129 | 70.66 | 70.57 | 23.3 % |
| 35 | 3.626 | 3.510 | −0.116 | 72.71 | 72.72 | 23.8 % |
| 36 | 5.079 | 4.966 | −0.113 | 74.77 | 74.63 | 24.1 % |
| 37 | 6.534 | 6.447 | −0.087 | 76.83 | 76.77 | 23.2 % |
| 38 | 7.993 | 7.914 | −0.079 | 78.88 | 78.68 | 23.7 % |
| 39 | 9.456 | 9.372 | −0.084 | 80.94 | 80.82 | 26.2 % |
| 40 | 10.923 | 10.847 | −0.076 | 82.99 | 82.97 | 27.5 % |
| 41 | 12.397 | 12.337 | −0.060 | 85.44 | 85.35 | 27.6 % |
| 42 | 13.877 | 13.836 | −0.041 | 87.51 | 87.50 | 29.6 % |
| 43 | 15.365 | 15.315 | −0.050 | 89.56 | 89.41 | 32.1 % |
| 44 | 16.861 | 16.827 | −0.034 | 91.62 | 91.55 | 33.8 % |
| 45 | 18.368 | 18.346 | −0.022 | 93.67 | 93.46 | 35.7 % |
| 46 | 19.885 | 19.869 | −0.016 | 95.73 | 95.61 | 37.6 % |
| 47 | 21.415 | 21.408 | −0.007 | 97.79 | 97.75 | 39.7 % |
| 48 | 22.959 | 22.951 | −0.008 | 99.84 | 99.66 | 42.1 % |
| 49 | 24.524 | 24.507 | −0.017 | 102.89 | 102.76 | 45.2 % |
| 50 | 26.101 | 26.096 | −0.005 | 104.95 | 104.90 | 46.3 % |
| 51 | 27.697 | 27.697 | 0.000 | 107.01 | 106.81 | 48.9 % |
| 52 | 29.315 | 29.323 | 0.008 | 109.07 | 108.96 | 50.5 % |
| 53 | 30.957 | 30.977 | 0.020 | 111.12 | 111.10 | 51.5 % |
| 54 | 32.627 | 32.659 | 0.032 | 113.18 | 113.01 | 53.0 % |
| 55 | 34.328 | 34.363 | 0.035 | 115.23 | 115.16 | 55.0 % |
| 56 | 36.064 | 36.110 | 0.046 | 117.29 | 117.30 | 56.5 % |
| 57 | 37.840 | 37.898 | 0.058 | 119.74 | 119.69 | 57.6 % |
| 58 | 39.662 | 39.718 | 0.056 | 121.80 | 121.59 | 58.9 % |
| 59 | 41.537 | 41.604 | 0.067 | 123.86 | 123.74 | 60.5 % |
| 60 | 43.475 | 43.548 | 0.073 | 125.91 | 125.89 | 61.9 % |
| 61 | 45.487 | 45.550 | 0.063 | 127.97 | 127.79 | 63.4 % |
| 62 | 47.587 | 47.646 | 0.059 | 130.03 | 129.94 | 65.1 % |
| 63 | 49.795 | 49.829 | 0.034 | 132.08 | 132.08 | 66.9 % |
| 64 | 52.133 | 52.099 | −0.034 | 134.14 | 133.99 | 68.9 % |

</details>
<!-- /generated:fig6-1-table -->

The difference reaches −0.48° at channel 3, which is why F1 failed. It changes smoothly within each group of 16 channels and steps between groups, after channels 16 and 32. In the manual's table the horizontal offsets change sign at the same places, so the steps probably mark the four groups of lasers. A noise source would not be smooth. A displaced optical centre would make the elevation depend on range, and it does not: each ring's median elevation was the same to 0.001° in every range band from 1–2 m to 20–60 m. Each ring carries one fixed elevation, taken from a table. The manual says the design values "are design values" and that the accurate ones are in each unit's angle-correction file. That file is not distributed with the dataset, so the recording itself is the best available calibration of this unit's elevations.

The tolerance of 0.3° was set without knowing how far a unit may depart from its design. F1 stays failed. The practical consequence is small for the course, because the driver computed the points with this unit's own angles, as far as the data can tell. It would matter to anyone who rebuilt rays from ring numbers and the manual's table: a 0.48° error is 17 cm at 20 m.

## 6.3 Beam divergence and the footprint

A laser beam is not a line. It leaves the sensor a few millimetres wide and spreads, so at range $r$ it lights a spot about $r\theta$ across for a divergence $\theta$. The detector sees the light from the whole spot, and the reported range describes the spot, not a point. On a flat wall that hardly matters. At the edge of a wall the spot can fall partly on the wall and partly on whatever is behind it.

The QT64 manuals give no beam divergence. Neither edition has the word. Section 6.4 measures the next best thing, the closest two surfaces can be and still give two echoes. Part F estimates the footprint from the data, where it enters the sensor model.

## 6.4 Multiple returns

When a footprint spans two surfaces, the detector receives two pulses, and a dual-return sensor can report both. The QT64 manuals list dual return as "First & Last" (2022) and "Last & First" (2024). In both editions, the first return is in the odd block and the last in the even block of each pair. The 2022 edition is not quite consistent with itself: its figure explaining packet timing labels the two blocks "Last" and "Strongest", "taking dual-return (last and strongest) as an example". The course's source list also records an earlier PandarQT edition that gives last and strongest, but its download was refused, so it is not quoted here.

The recording settles the question as far as the data can. Grouped by ring and azimuth, the 342 sweeps hold 9,931,372 slots with two points, 170 with one and none with three. In 95.7 % of the pairs the two points are identical: one surface, reported twice. In 4.3 % they differ by more than 10 cm. In every one of those 424,017 differing pairs, the point with the earlier timestamp is the nearer. First and last predicts exactly that. Last and strongest predicts that the last echo, the farther, would sit in whichever block the driver stamps consistently, never a perfect split by range. The one assumption in this argument is that the driver stamps the blocks of a packet in order, and the next paragraph supports it.

The two points of a pair are stamped 166.65 µs apart, the time between two rounds of firing. The manual says the two blocks of a dual-return round start at the same time. So the driver stamps the second echo as if it came one round later. On a walking platform that is harmless: 166.67 µs at 1.5 m/s is 0.25 mm.

How close can the two surfaces be? Among the pairs that differ at all, the smallest separation was 0.31 m. One per cent were closer than 0.89 m and five per cent closer than 1.11 m. Below some separation the two pulses merge into one and the sensor reports a single echo, twice. A pulse of length $\tau$ cannot separate surfaces closer than about $c\tau/2$, so a cut-off near 0.3 to 0.9 m points to a pulse of a few nanoseconds. That is an inference. The manual does not state the pulse width.

Where are the differing pairs? The labels of Chapter 5 answer it:

<!-- generated:pairs-table -->
| Survey label under the return | all returns | near echo of a differing pair | far echo |
|---|---:|---:|---:|
| unlabelled | 0.9 % | 4.1 % | 4.3 % |
| planar | 53.9 % | 3.8 % | 29.8 % |
| edge | 43.3 % | 85.6 % | 62.8 % |
| thin | 0.2 % | 0.6 % | 0.9 % |
| vegetated | 1.7 % | 5.9 % | 2.2 % |
<!-- /generated:pairs-table -->

The near echo of a differing pair lies on an edge four times out of five, against two times in five for returns in general. Vegetated points are 3.5 times over-represented. This is what a footprint straddling a depth step would produce, and it agrees with the mixed pixels of Section 6.6. The far echo falls back onto planar surfaces much more often: the wall behind the window reveal, the ground behind the hedge.

## 6.5 Intensity and reflectivity

The PCD files carry an `intensity` field. The packet format in the manual has a one-byte "reflectivity" per point, "Reflectivity Value = Reflectivity × 1 %", and the feature list mentions "Nonlinear Reflectivity Mapping". So the value is a processed reflectivity with a ceiling of 255, not a measure of received power.

On the surveyed planar patches of Section 6.8 it behaves like that. Within 4 m and at incidence below 30° the median is 255: saturated, with no information left. It falls with incidence, at 6–10 m from 217 at 0–15° to 33 at 75–90°, and it falls with range. Two returns from the same wall at different angles therefore have different intensities. Intensity used as a material cue in later chapters has to be compared at similar range and incidence, or corrected for both.

## 6.6 Systematic effects

**Mixed pixels.** A footprint on a depth edge gives a range somewhere between the two surfaces, or two echoes, as Section 6.4 measured. Single-return pipelines see the in-between points as a fringe of floating points behind every window and doorway.

**Incidence angle.** At a grazing angle the footprint stretches along the surface and the echo is spread in time. The table under Figure 6.2 shows the noise along the beam rising from about 1.2 cm to 1.6–2.9 cm beyond 75°.

**Range bias.** The median residual from the survey, before any centring, is −2.0 cm at 2–4 m (the return lands behind the surveyed surface) and +3.2 cm beyond 25 m (in front of it). It is close to zero between 4 and 15 m. These numbers mix the sensor's bias with what remains of the reference trajectory's error, and this lab cannot separate the two. The manual's "±3 cm (typical)" accuracy covers all of them.

**Wet and dark surfaces.** A wet or dark surface returns less light, and a mirror-like one returns it elsewhere. The intensity table shows the first half of that. This chapter has no surface known to be wet, and measures nothing about wetness.

## 6.7 Beams that return nothing

A firing that produces no echo leaves no point in the recording. It does not leave a point at zero range, and it does not set a flag. The only trace is the gap in the fixed grid of 600 firings per ring and turn. Figure 6.1 counts those gaps. Overall, 24 % of firings left nothing:

- the top channels, which look up to +52°, return nothing for 69 % of their firings: sky
- channels 8 to 22, pointing down at the ground and the lower walls, miss less than 1.4 %
- the lowest three channels miss about 11 %, for a reason this chapter did not test

Sky is the large case. Absorbing surfaces, mirrors and glass, and anything beyond the range limit look the same in the recording. The manual's range capability is 20 m at 10 % reflectivity. Brighter surfaces return from farther, and the sweeps here contain returns out to about 60 m, where the course cuts them.

The distinction matters in Part D. A beam that returned nothing still says that space along it was empty up to some range, and a map that ignores missing beams loses that evidence.

## 6.8 Noise models for range

The manual gives range precision as 2 cm (typical) and defines it as the standard deviation of repeated measurements under the same conditions. A hand-held sensor never repeats a measurement, so the lab estimates the spread from planar surfaces the survey knows instead.

Each return of the 342 sweeps is placed in the survey frame with the reference trajectory. It is kept if its nearest survey point is labelled planar (Chapter 5) and lies within 15 cm. Its signed distance from the survey plane along the survey normal, oriented towards the sensor, is the residual. Pose errors move all the returns of a patch together, so the residuals of each (sweep, 0.5 m survey cell) with at least 10 returns are centred on their median. What remains is the spread of the sensor, plus a few millimetres of the survey's own roughness. Dividing by the cosine of the incidence angle converts the spread along the normal into spread along the beam.

Two checks were written before the run. N1 required the range noise at 2–10 m and incidence below 30° to lie between 1 and 3 cm, bracketing the manual's 2 cm. It is **1.20 cm**, from 627,965 returns. N2 tests the estimator rather than the sensor. Adding Gaussian noise of 3 cm along every beam should raise that value to $\sqrt{1.20^2 + 3^2} = 3.23$ cm. It rose to 3.17 cm, within the required 10 %.

<figure class="plate">
<!-- generated:fig6-2-chart -->
<svg class="chart" viewBox="0 0 640 300" role="img" aria-labelledby="f62t f62d">
<title id="f62t">Range noise of the QT64 on surveyed planar patches against the angle of incidence</title>
<desc id="f62d">Robust standard deviation along the beam, in centimetres, for three range bands. Up to 60 degrees of incidence all values lie between 1.1 and 1.4 cm, below the manual's 2 cm, drawn as a dashed line. Beyond 60 degrees they rise, to between 1.6 and 2.7 cm at 75 to 90 degrees. Values in the table below.</desc>
<line class="grid" x1="52" x2="530" y1="256.0" y2="256.0"/><text class="tick" x="46" y="260.0" text-anchor="end">0</text>
<line class="grid" x1="52" x2="530" y1="196.5" y2="196.5"/><text class="tick" x="46" y="200.5" text-anchor="end">1</text>
<line class="grid" x1="52" x2="530" y1="137.0" y2="137.0"/><text class="tick" x="46" y="141.0" text-anchor="end">2</text>
<line class="grid" x1="52" x2="530" y1="77.5" y2="77.5"/><text class="tick" x="46" y="81.5" text-anchor="end">3</text>
<line class="grid" x1="52" x2="530" y1="18.0" y2="18.0"/><text class="tick" x="46" y="22.0" text-anchor="end">4</text>
<text class="tick" x="46" y="12" text-anchor="end">cm</text>
<text class="tick" x="52.0" y="272" text-anchor="middle">0°</text>
<text class="tick" x="131.7" y="272" text-anchor="middle">15°</text>
<text class="tick" x="211.3" y="272" text-anchor="middle">30°</text>
<text class="tick" x="291.0" y="272" text-anchor="middle">45°</text>
<text class="tick" x="370.7" y="272" text-anchor="middle">60°</text>
<text class="tick" x="450.3" y="272" text-anchor="middle">75°</text>
<text class="tick" x="530.0" y="272" text-anchor="middle">90°</text>
<text class="tick" x="291.0" y="294" text-anchor="middle">angle between the beam and the surface normal</text>
<line class="ref" x1="52" x2="530" y1="137.0" y2="137.0"/>
<polyline class="line s1" points="91.8,183.0 171.5,181.3 251.2,177.0 330.8,176.3 410.5,176.2 490.2,96.6"/>
<circle class="dot s1" cx="91.8" cy="183.0" r="4"><title>2–4 m, 0–15°: 1.23 cm (47,529 returns)</title></circle>
<circle class="dot s1" cx="171.5" cy="181.3" r="4"><title>2–4 m, 15–30°: 1.26 cm (156,790 returns)</title></circle>
<circle class="dot s1" cx="251.2" cy="177.0" r="4"><title>2–4 m, 30–45°: 1.33 cm (1,273,354 returns)</title></circle>
<circle class="dot s1" cx="330.8" cy="176.3" r="4"><title>2–4 m, 45–60°: 1.34 cm (2,274,485 returns)</title></circle>
<circle class="dot s1" cx="410.5" cy="176.2" r="4"><title>2–4 m, 60–75°: 1.34 cm (468,290 returns)</title></circle>
<circle class="dot s1" cx="490.2" cy="96.6" r="4"><title>2–4 m, 75–90°: 2.68 cm (6,430 returns)</title></circle>
<polyline class="line s2" points="91.8,184.7 171.5,182.9 251.2,180.4 330.8,176.5 410.5,170.2 490.2,142.7"/>
<circle class="dot s2" cx="91.8" cy="184.7" r="4"><title>4–6 m, 0–15°: 1.20 cm (74,879 returns)</title></circle>
<circle class="dot s2" cx="171.5" cy="182.9" r="4"><title>4–6 m, 15–30°: 1.23 cm (201,776 returns)</title></circle>
<circle class="dot s2" cx="251.2" cy="180.4" r="4"><title>4–6 m, 30–45°: 1.27 cm (189,030 returns)</title></circle>
<circle class="dot s2" cx="330.8" cy="176.5" r="4"><title>4–6 m, 45–60°: 1.34 cm (128,406 returns)</title></circle>
<circle class="dot s2" cx="410.5" cy="170.2" r="4"><title>4–6 m, 60–75°: 1.44 cm (1,340,650 returns)</title></circle>
<circle class="dot s2" cx="490.2" cy="142.7" r="4"><title>4–6 m, 75–90°: 1.90 cm (14,512 returns)</title></circle>
<polyline class="line s3" points="91.8,192.5 171.5,191.3 251.2,187.8 330.8,185.2 410.5,168.2 490.2,158.1"/>
<circle class="dot s3" cx="91.8" cy="192.5" r="4"><title>6–10 m, 0–15°: 1.07 cm (37,959 returns)</title></circle>
<circle class="dot s3" cx="171.5" cy="191.3" r="4"><title>6–10 m, 15–30°: 1.09 cm (109,032 returns)</title></circle>
<circle class="dot s3" cx="251.2" cy="187.8" r="4"><title>6–10 m, 30–45°: 1.15 cm (249,145 returns)</title></circle>
<circle class="dot s3" cx="330.8" cy="185.2" r="4"><title>6–10 m, 45–60°: 1.19 cm (271,320 returns)</title></circle>
<circle class="dot s3" cx="410.5" cy="168.2" r="4"><title>6–10 m, 60–75°: 1.48 cm (366,717 returns)</title></circle>
<circle class="dot s3" cx="490.2" cy="158.1" r="4"><title>6–10 m, 75–90°: 1.64 cm (310,081 returns)</title></circle>
<line class="line s1" x1="538" x2="552" y1="96.6" y2="96.6"/><text class="lab" x="558" y="100.6">2–4 m</text>
<line class="ref" x1="538" x2="552" y1="137.0" y2="137.0"/><text class="lab" x="558" y="141.0">manual, 2 cm</text>
<line class="line s2" x1="538" x2="552" y1="151.0" y2="151.0"/><text class="lab" x="558" y="155.0">4–6 m</text>
<line class="line s3" x1="538" x2="552" y1="165.0" y2="165.0"/><text class="lab" x="558" y="169.0">6–10 m</text>
</svg>
<!-- /generated:fig6-2-chart -->
<figcaption><b>Figure 6.2.</b> Range noise along the beam against the angle of incidence, for three range bands. Robust standard deviation (1.4826 × MAD) of residuals from surveyed planar patches, centred per patch and sweep. Code: <code>labs/ch06/noise.py</code>, <code>chart.py</code>.</figcaption>
</figure>

<!-- generated:fig6-2-table -->
| Range | incidence | returns | spread along the normal (cm) | along the beam (cm) | median intensity |
|---|---|---:|---:|---:|---:|
| 1–2 m | 0–15° | 16,533 | 1.22 | 1.25 | 255 |
| 1–2 m | 15–30° | 23,737 | 1.16 | 1.25 | 255 |
| 1–2 m | 30–45° | 10,514 | 1.23 | 1.52 | 247 |
| 1–2 m | 45–60° | 7,970 | 1.07 | 1.71 | 244 |
| 1–2 m | 60–75° | 1,821 | 0.75 | 2.00 | 253 |
| 1–2 m | 75–90° | 924 | 0.49 | 2.92 | 244 |
| 2–4 m | 0–15° | 47,529 | 1.20 | 1.23 | 255 |
| 2–4 m | 15–30° | 156,790 | 1.15 | 1.26 | 255 |
| 2–4 m | 30–45° | 1,273,354 | 1.02 | 1.33 | 211 |
| 2–4 m | 45–60° | 2,274,485 | 0.81 | 1.34 | 199 |
| 2–4 m | 60–75° | 468,290 | 0.63 | 1.34 | 178 |
| 2–4 m | 75–90° | 6,430 | 0.53 | 2.68 | 199 |
| 4–6 m | 0–15° | 74,879 | 1.18 | 1.20 | 247 |
| 4–6 m | 15–30° | 201,776 | 1.13 | 1.23 | 244 |
| 4–6 m | 30–45° | 189,030 | 1.01 | 1.27 | 229 |
| 4–6 m | 45–60° | 128,406 | 0.81 | 1.34 | 217 |
| 4–6 m | 60–75° | 1,340,650 | 0.55 | 1.44 | 139 |
| 4–6 m | 75–90° | 14,512 | 0.40 | 1.90 | 67 |
| 6–10 m | 0–15° | 37,959 | 1.05 | 1.07 | 217 |
| 6–10 m | 15–30° | 109,032 | 0.99 | 1.09 | 211 |
| 6–10 m | 30–45° | 249,145 | 0.89 | 1.15 | 199 |
| 6–10 m | 45–60° | 271,320 | 0.74 | 1.19 | 166 |
| 6–10 m | 60–75° | 366,717 | 0.47 | 1.48 | 40 |
| 6–10 m | 75–90° | 310,081 | 0.36 | 1.64 | 33 |
| 10–15 m | 0–15° | 11,647 | 0.85 | 0.87 | 169 |
| 10–15 m | 15–30° | 33,284 | 0.86 | 0.93 | 163 |
| 10–15 m | 30–45° | 41,322 | 0.84 | 1.06 | 130 |
| 10–15 m | 45–60° | 31,843 | 0.75 | 1.21 | 97 |
| 10–15 m | 60–75° | 12,111 | 0.57 | 1.59 | 35 |
| 10–15 m | 75–90° | 42,265 | 0.35 | 2.00 | 38 |
| 15–25 m | 0–15° | 1,248 | 0.79 | 0.80 | 112 |
| 15–25 m | 15–30° | 3,014 | 0.92 | 0.99 | 106 |
| 15–25 m | 30–45° | 1,369 | 0.92 | 1.14 | 70 |
| 15–25 m | 45–60° | 426 | 0.96 | 1.51 | 29 |
<!-- /generated:fig6-2-table -->

Three things in the table were not expected. The noise does not grow with range: 1.2 cm at 4–6 m, 0.9 cm at 10–15 m and 0.8 to 1.0 cm at 15–25 m, where the survey has few patches. It is also lower than the manual's figure, which is a typical value for unspecified targets. And the spread along the normal shrinks towards grazing angles, from 1.2 cm to 0.4 cm, as $\sigma_r\cos\theta$ predicts, while the spread along the beam grows. A surface seen at a grazing angle is therefore well constrained in depth and poorly constrained along the beam. A sensor model for fusion has to carry this, and Part F's does.

The near returns at 1–4 m and low incidence are also the saturated ones of Section 6.5. Whether saturation adds noise there is plausible, and untested.

**A bug that inflated the noise.** The first full run gave N1 = 1.61 cm, and it passed. The normals came from PCA, whose sign is arbitrary, so within one patch some residuals were measured along $\mathbf n$ and some along $-\mathbf n$. Centring then mixed a pose offset of one sign with its mirror image. With every normal turned towards the sensor the value fell to 1.20 cm. N2 had passed both times. It adds noise along each beam with the same sign convention as the residual, so it could not see a sign error. A check of the estimator caught nothing because it shared the estimator's mistake.

## 6.9 What a recorded point cloud keeps

The raw PCD of a sweep has six fields per point: `x y z` in single precision, `intensity`, `timestamp` as a double, and `ring`. Against the manual's packet format, this is what survives:

| Packet information | In the recording? |
|---|---|
| firing schedule | yes: `ring` and the azimuth give the channel and the round; timestamps include the per-channel offsets $\Delta t(n)$ to within 0.22 µs (F3) |
| return mode | no; the packet has a Return Mode byte (0x3B for dual return), but the sequence's ROS 2 bag holds only the driver's point clouds (`sensor_msgs/PointCloud2` on `/hesai/pandar`), so the mode is inferred from the echo order (F4) |
| which echo is first | no field; the earlier timestamp, because the driver stamps the second echo one round later |
| whether a firing produced no echo | no; only as a gap in the 600-firing grid |
| angle-correction table | no; each ring's elevation is recoverable from the points (Figure 6.1) |
| time | seconds since 1970 as a `float64`, which at 1.7 × 10⁹ s resolves 0.24 µs |

The last row has a practical edge. F3 first failed for ring 0 alone, because the check looked for the latest ring-0 time before $t + 1$ ns, and at this epoch $t + 1\text{ ns} = t$ in double precision. The data was right and the check was wrong. Chapter 4 met the same arithmetic in space. Here it appears in time.

## Run it yourself

Both labs read every twentieth raw sweep of Keble College 04 from the zipped recording. On the course's compute server `firing` took 12 s and `noise` 2 minutes. `noise` also needs Chapter 1's survey and Chapter 5's labels.

```bash
python -m pytest tests/test_ch06.py
SPIRES_ROOT=<dataset root> python -W error -m labs.ch06.firing runs/ch06/firing --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch06.firing runs/ch06/firing
SPIRES_ROOT=<dataset root> python -W error -m labs.ch06.noise runs/ch01 results/ch05/classify/full/labels.npz runs/ch06/noise --smoke
SPIRES_ROOT=<dataset root> python -W error -m labs.ch06.noise runs/ch01 results/ch05/classify/full/labels.npz runs/ch06/noise
python labs/ch06/chart.py runs/ch06
```

`firing` ends with `"PASS": false`, the F1 failure, and `noise` with `"PASS": true`. Published outputs are in `results/ch06/`. Values to compare:

| File and key | Value |
|---|---|
| `firing/full/firing.json`, `F1.max_abs_diff_deg` | 0.47900 |
| `firing/full/firing.json`, `F4.pairs_differing` | 424017 |
| `noise/full/noise.json`, `N1.sd_range_cm` | 1.1993 |
| `noise/full/noise.json`, `pairs.sep_m.min` | 0.30800 |

## Exercises

1. **Picoseconds.** How long is the round trip of light for a range difference of 1 cm, and for the 0.31 m of the closest resolved pair?
   *Answer: $2 \times 0.01/c = 66.7$ ps; $2 \times 0.31/c = 2.07$ ns*
2. **Points per second.** From 64 channels, 0.6° and 10 Hz, how many points per second does dual return produce? Compare with the manual.
   *Answer: $64 \times 600 \times 10 \times 2 = 768{,}000$, the manual's figure. The recording holds about 24 % fewer, because firings with no echo leave no point*
3. **A late stamp.** The second echo is stamped 166.67 µs late. The operator turns at 90°/s. How far does a return at 20 m move if it is de-skewed with that time?
   *Answer: $\pi/2 \times 166.67\times10^{-6} \times 20 = 5.2$ mm, against 0.25 mm from walking at 1.5 m/s*
4. **Resolution of a timestamp.** Show that a `float64` holding $1.71\times10^9$ s has a resolution of $2^{-22}$ s.
   *Answer: $2^{30} \le 1.71\times10^9 < 2^{31}$, so the unit in the last place is $2^{30-52} = 2^{-22} = 2.4\times10^{-7}$ s*
5. **Between the rings.** Near the horizon the channels are 1.45° apart. At what range does the gap between two rings exceed 30 cm?
   *Answer: $0.30/\tan 1.45° = 11.9$ m*
6. **Grazing.** Why does the spread along the normal fall towards grazing angles while the spread along the beam rises? What would pure range noise of 1.2 cm give along the normal at 80°?
   *Answer: range noise projects onto the normal as $\sigma_r\cos\theta$; $1.2\cos 80° = 0.21$ cm. The measured 0.35–0.5 cm, and the rise along the beam, add the footprint's spread to that*
7. **A check that cannot fail.** N2 passed with the sign bug in place. Design a check of the estimator that would have caught it.
   *Answer: one option is to rotate every survey normal by a random sign before the run and require N1 to stay unchanged. With the bug it would not, because the result depends on the signs. Another is synthetic returns on a plane with a known per-patch offset*

## References

Marks follow the course convention: **[I]** implemented here, **[R]** re-run here, **[P]** discussed from the source.

- Hesai Technology. *PandarQT 64-Channel Short-Range Mechanical LiDAR User Manual*, Q01-en-220410 and Q01-en-241210. The specifications, channel table and firing times used throughout. [P]
- Wehr, A. and Lohr, U. (1999). Airborne laser scanning: an introduction and overview. *ISPRS Journal of Photogrammetry and Remote Sensing* 54(2–3), 68–82. Pulsed and continuous-wave ranging. [P]
- Tang, P., Akinci, B. and Huber, D. (2009). Quantification of edge loss of laser scanned data at spatial discontinuities. *Automation in Construction* 18(8), 1070–1083. Mixed pixels. [P]
- Soudarissanane, S., Lindenbergh, R., Menenti, M. and Teunissen, P. (2011). Scanning geometry: influencing factor on the quality of terrestrial laser scanning points. *ISPRS Journal of Photogrammetry and Remote Sensing* 66(4), 389–399. Incidence angle and range noise. [P]
- Tao, Y. et al. (2025). The Oxford Spires Dataset: benchmarking large-scale LiDAR-visual localisation, reconstruction and radiance field methods. *International Journal of Robotics Research*. doi:10.1177/02783649251369905. The rig and the recording. [P]

## State of this chapter

| Item | Status |
|---|---|
| 6.1–6.3 ranging, scanning, footprint | written; beam divergence not given by the manual and not measured here |
| 6.2 ring geometry | measured; **F1 fails** (0.48°), cause tested (one fixed elevation per ring, no range dependence); F2 passes |
| 6.4 multiple returns | measured; F4 passes on 424,017 pairs; one earlier manual edition not obtained |
| 6.5 intensity | measured on planar patches; saturation at short range |
| 6.6 systematic effects | mixed pixels and incidence measured; range bias not separable from pose error here; wet surfaces not in the data |
| 6.7 missing beams | measured per channel; the cause of the 11 % gap in the lowest channels not tested |
| 6.8 range noise | N1 and N2 pass after the normal-sign fix; first-run value kept in the lab's history |
| 6.9 what the recording keeps | measured; F3 passes after a fix to the check |
| Exercises | answers checked by hand or read from the runs |
| Re-run from a clean clone of commit `487ccc5` | all four result files byte-identical; 42 tests pass |
