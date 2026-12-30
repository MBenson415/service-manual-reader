# Reconstructed Schematic: TCE3331

Photos analyzed: **7** (4 top, 3 bottom, 0 additional) | Model: `claude-sonnet-5-5` | Alignment: `vertical` | Layer estimate: `single-sided`

> **DRAFT RECONSTRUCTION FROM BOARD PHOTOS ALONE**: Verify uncertain values (`?`), semiconductor pinouts, and obscured copper traces with a multimeter before powering or modifying the circuit.

## Circuit Overview
Toy or game sound/voice board. The AS-516 16-pin DIP is the main sound/control IC. Two vertical COB voice modules supply sound data. Two small TO-92 transistors drive a speaker through the connected wires. Two slide switches on the solder side select modes or volume.
- Board type: Single-sided through-hole PCB (phenolic, brown) with two vertical voice/COB daughter modules
- Visual observation: Silkscreen has only the board name TCE3331, 'D' marks and component outlines; there are no reference designators, so all designators are provisional.
- Visual observation: Photos show different stages. The overhead photo has the original/older electrolytics. Image 2 is labelled 'recapped' and shows the electrolytics in tidier positions.
- Visual observation: Film capacitor C4 (orange) hangs off the left edge in the overhead photo. In the bottom photos 7 and 8 it is mounted on the solder side with extended leads, and a taped lead is visible in image 5.
- Visual observation: Long bare bodge wire on the solder side (images 7 and 8) from a pad near slide switch S2 across the board toward the lower-left pads.
- Visual observation: Short bridging solder or wire links across pads near the top of the solder side (images 7 and 8).
- Visual observation: Flux and corrosion residue on the solder side, with rusty slide-switch bodies and green/brown corrosion on some traces and an exposed copper strip mid-board.
- Visual observation: Speaker/switch wires (orange, white, yellow, black, orange/white) are soldered directly to the solder side near the upper-right in the raw bottom view.
- Visual observation: Brown residue and a solder splash are visible around J1 and the top-left of the component side.

## Reconstruction Passes
- Pass 1 (inventory & alignment, claude-sonnet-5-5): identified 41 component(s), 6 functional block(s) across 8 view(s).
- Bottom-to-top alignment: flip_axis='vertical', bottom_rotation_cw=0°.
- Pass 2 (aligned copper trace, claude-sonnet-5-5): netted 0/41 components (0%), 30 uncertain value(s).
- Pass 3 (high-res aligned 2x2 quadrants, 4/4 calls): +13 newly netted (C13, C5, JP2, R10, R11, R16, R5, R6, R7, R8, R9, S2, W1), 0 value update(s).
- Alignment landmarks: J1 3-pin header is top-left on the top photo and its 3 pads are bottom-left on the raw bottom, so left and right stay and top and bottom swap; The TCE3331 label is bottom-left on top and top-left on the raw bottom, and reads normally in the raw bottom photo; The chamfered corner is upper-right on top and lower-right on the raw bottom; The mounting hole near the chamfer (0.69,0.22) matches the raw bottom hole at about (0.66,0.77), which becomes (0.66,0.23) after the vertical flip; The two slide switches are on the right edge of the raw bottom and sit over the two 5-pad silkscreen boxes on the right of the top

## Summary
- Components identified: **41**
- Components with resolved connections: **13** (32% coverage)
- Resolved nets: **27**
- Unresolved / uncertain components: **28**

## Functional Blocks
- **Input Connector** (J1) — 3-pin header bringing in power or signal.
- **Sound/Control IC** (IC1, C1, C2, C3, C5, D1, JP1, JP2) — AS-516 DIP-16 with timing and decoupling passives and wire jumpers.
- **Voice Modules** (M1, M2) — Two vertical COB voice daughterboards.
- **Audio Driver** (Q1, Q2, R12, R13, R14, R15, R16, C6, C13, C12) — TO-92 transistors with bias resistors and coupling capacitors driving the speaker.
- **Mode Switches** (S1, S2, R6, R7, R8, R9, C11) — Two solder-side slide switches with their resistor networks.
- **Filtering/Bias** (C7, C8, C9, C10, C4, R1, R2, R3, R4, R5, R10, R11, W1) — Electrolytics and resistors for decoupling and signal conditioning.

## Component Inventory (BOM)
| Designator | Type | Value | Grid | Package | Markings / Notes | Conf. |
| --- | --- | --- | --- | --- | --- | --- |
| J1 | connector | 3-pin 2.54mm header | A1 | right-angle header | cream housing, 3 pins; red/white/blue wires | high |
| IC1 | ic | AS-516 | B2 | DIP-16 | AS-516 | high |
| M1 | module | voice/COB daughterboard (plain face visible) | B3 | vertical daughterboard | brown strip with gold edge pads | medium |
| M2 | module | voice/COB daughterboard with black epoxy blob | B4 | vertical daughterboard | gold-finger pattern, black COB epoxy | medium |
| Q1 | transistor | NPN_TO92 | A4 | TO-92 | black TO-92, face unreadable | medium |
| Q2 | transistor | ? | B4 | TO-92 | black TO-92, face unreadable | medium |
| D1 | diode | 1N4148 | B2 | axial | small red-brown glass axial body | low |
| R1 | resistor | 220k | B1 | axial | yel-?-?-gold | low |
| R2 | resistor | 51k | B1 | axial | tan body, orange/yellow bands? | low |
| R3 | resistor | 2.2k | B2 | axial | small, bands unclear | low |
| R4 | resistor | 5.1k | B2 | axial | red, green?, orange? bands | low |
| R5 | resistor | 33k | C2 | axial | orange-orange-?-gold? | low |
| R6 | resistor | 43k | C2 | axial | yellow/orange bands | low |
| R7 | resistor | 1k | C2 | axial | brn-blk-red? bands | low |
| R8 | resistor | 270k | D3 | axial | red-?-violet-? bands | low |
| R9 | resistor | 47k | D3 | axial | orange/yellow bands | low |
| R10 | resistor | 10k | B3 | axial | brn-blk-org? bands | low |
| R11 | resistor | 22k | A3 | axial | orange/red bands | low |
| R12 | resistor | 10k | B3 | axial | bands unclear | low |
| R13 | resistor | 10k | C3 | axial | bands unclear | low |
| R14 | resistor | 1k | C3 | axial | bands unclear | low |
| R15 | resistor | 4.7k | C4 | axial | bands unclear | low |
| R16 | resistor | 4.7k | B4 | axial | yel-?-? bands | low |
| C1 | capacitor | 100n | A2 | radial film | orange polyester film, unreadable | low |
| C2 | capacitor | 10n | B2 | radial film | orange film, 2A 103J-like | low |
| C3 | capacitor | 10n | B2 | radial film | orange film, 2A 103J | low |
| C4 | capacitor | 100n | A2 | radial film | orange film, relocated | low |
| C5 | capacitor | 0.01uF 100V | B3 | radial film | 92A 103J; 0.01uF 100V (orange film) | medium |
| C6 | capacitor | ? | B3 | radial disc | orange-tan ceramic disc, unreadable | low |
| C7 | capacitor_electrolytic | 220u | B1 | radial | black can, '220uF 25V'-like; electrolytic, value not clearly legible | low |
| C8 | capacitor_electrolytic | 100u | A2 | radial | navy can | low |
| C9 | capacitor_electrolytic | 47u | B2 | radial | black can, '50?' visible | low |
| C10 | capacitor_electrolytic | ? | C2 | radial | black can | low |
| C11 | capacitor_electrolytic | 47u | C3 | radial | black can, +/-20%, 85C | low |
| C12 | capacitor_electrolytic | 10u | C4 | radial | black can, 85C | low |
| C13 | capacitor_electrolytic | 2.2u | A4 | radial | navy 'Tackcon' 50V; 2.2uF 50V (blue electrolytic) | medium |
| S1 | switch | SPDT slide switch | D2 | slide, through-hole | metal-body slide, solder side; solder-side slide switch, orange wire attached | medium |
| S2 | switch | SPDT slide switch | D3 | slide, through-hole | metal-body slide, solder side; solder-side slide switch, orange/white wires atta | medium |
| JP1 | jumper | bare wire link | B1 | axial wire | tinned wire | high |
| JP2 | jumper | bare wire link | C2 | axial wire | tinned wire | high |
| W1 | jumper | bodge wire (rework) | B3 | wire | long bare wire on solder side | medium |

## Traced Copper Paths & Power Rails
- BUS1: the wide corroded copper bus (solder side, about B2-C2, y≈0.46) runs left to right into S1 and has a vertical stub down to the IC1 bottom-row pad at x≈0.41, which is pin 8. This is the only high-confidence net, so S1.1 and IC1.8 are tied to BUS1.
- IC1 footprint: in the aligned bottom view, the lower pad row at B2 (y≈0.50) is pins 1-8 left to right, and the upper row (y≈0.42) is pins 9-16 right to left. Pin 16 is the top-left pad, assumed VCC. The VCC identification is unconfirmed.
- J1: pad 1 and pad 2 run down and right along the top edge. The y≈0.11 track leads to the isolated pad at about B1 (0.41,0.13), which is the likely C7 or R-network node. I labelled that nJ1_2. J1.3 is assumed ground and is unconfirmed.
- M1 and M2 are the two vertical 10-pad strips at B3 and B4. Their pads are partly hidden or bridged by flux and rework solder. Their pin-to-net assignments are speculative.
- Image 4 shows a rework wire running from the top-left of the board down to the S1 pad area. A second bodge solder line runs in B3 between two pads at y≈0.60. I mapped it only as W1 and it is unverified.
- Many component nets are tied by layout proximity only, not by a followed track. Every such pin is marked ?, and the lead-to-lead nets are unverified.
- Left-edge solder-side metal at A2 (bent jumper wire) is probably a component lead or JP1/C4 lead, not a track.

## DMM Continuity & Verification Checklist
- **IC1 pin 8 ↔ S1 pin 1**: Confirm the wide bus is a common GND/supply rail
- **IC1 pin 16 ↔ J1 pin 1**: Identify the VCC pin and J1 pin function
- **J1 pin 3 ↔ BUS1**: Confirm J1 ground
- **J1 pin 2 ↔ C7 +**: Confirm the isolated pad at B1
- **M1 pin 10 ↔ BUS1**: Module pads covered in flux and solder
- **M2 pin 1 ↔ Q1 collector**: Pad near epoxy blob is obscured
- **W1 end A ↔ W1 end B**: Bodge wire endpoints are hidden under solder; record the pads they land on
- **S2 pin 1 ↔ orange wire pad**: Pins are hidden under the switch can
- **JP1 end 1 ↔ JP1 end 2**: Confirm which solder pads the bare link bridges
- **JP2 end 1 ↔ R6 pin 1**: Confirm JP2 pad assignment at C2
- **J1 left pad to left-edge trace: confirm it is GND and where it ends**: Verify continuity
- **J1 middle pad to the pad near JP1: confirm the trace and the net name**: Verify continuity
- **J1 right pad: trace is not clear, check with a meter**: Verify continuity
- **JP1 pad to R4 and R5 area: pad assignments uncertain**: Verify continuity
- **C7, C8 and C9 negative leads to the GND bus: confirm**: Verify continuity
- **IC1 pin-to-pad mapping along the solder pad rows: many pins are bridged by solder, check with a meter**: Verify continuity
- **W1 end points: confirm which pads it ties**: Verify continuity
- **R3 bands: read after lifting C2 or using a meter**: Verify continuity
- **M1 and M2 pad rows are heavily bridged with solder; check each pin with a meter**: Verify continuity
- **C13 leads are hidden under the capacitor body; confirm which lead goes to the left-edge pad cluster**: Verify continuity
- **C6 leads go to two holes next to the M1/M2 strips; trace their pads in A3/B3 of the crop**: Verify continuity
- **R10 and R11 share the white silkscreen jumper outline (A3 on the top); confirm whether the R11 lead is bridged to R10 or its own pad**: Verify continuity
- **Q1 and Q2 pin order is unconfirmed; the pads are under the transistor bodies**: Verify continuity
- **W1 far end: follow the white wire beyond the crop to find its second pad; the near end is the bottom pad around B3/C3 of the crop**: Verify continuity
- **No global nets (GND, VCC, BUS1) have been confirmed in this quadrant; confirm which long green traces are the supply and ground rails**: Verify continuity
- **C11 and C12 negative leads: check continuity to the ground pour/trace at the lower right (B4/C4). Net assumed to be GND.**: Verify continuity
- **S2 common pin: confirm which of its three solder pads goes to the orange wire, and whether any pad joins the 5-pin header row in D3.**: Verify continuity
- **R7, R8, R9: confirm which ends join the 5-pin header box in D3 and which go to the nets of C11 and R10/R11. No net is confirmed yet.**: Verify continuity
- **R12-R15 and Q2: the pads at the bottom (B3/C4) are mostly hidden by wires and solder blobs. Q2 pin order is unverified, and the C/B/E assignment depends on the unread part marking.**: Verify continuity
- **Check whether any of the nets n_r10a/n_r10b, n_r11a/n_r11b, n_r16a/n_r16b, n_c5a/n_c5b, n_c13p/n_c13n or n_w1a/n_w1b reach this quadrant. None is visibly joined in the crops.**: Verify continuity
- **R6 left pad (about 1050,715 in the bottom crop) joins a copper trace running left and down. Its far end is not in this quadrant.**: Verify continuity
- **R6 right pad (about 1245,715) joins a trace running up and left that parallels the board-edge track. Its far end is not in this quadrant.**: Verify continuity
- **S1 left pin (about 1050,860) joins the wide copper trace running left at y~870. Net name still to be assigned from the neighbouring quadrant.**: Verify continuity
- **S1 other two pins are hidden under the switch body, so n_s1b and n_s1c keep the ? suffix.**: Verify continuity
- **C10 pads (about 880,630 and 915,675) appear to join traces heading left. Polarity is unconfirmed, so check the stripe on the can.**: Verify continuity
- **JP2 bottom pads are not clearly visible at the crop edge. Confirm the nets at both ends.**: Verify continuity
- **R5 pad nets are not in this quadrant's bottom crop. Check the central quadrant.**: Verify continuity
- **R7 and R8 pads are at the crop bottom edge. Their nets need the lower-right quadrant to be confirmed.**: Verify continuity
- **Component values to measure (30) ↔ C1, C10, C11, C12, C2, C3, C4, C6, C7, C8, C9, D1, Q1, Q2, R1, R10, R11, R12, R13, R14, R15, R16, R2, R3, R4, R5, R6, R7, R8, R9**: Markings or color bands were obscured/ambiguous — confirm with DMM or closer macro shot
- **Unverified copper traces (27) ↔ C1, C10, C11, C12, C2, C3, C4, C7, C8, C9, D1, IC1, J1, JP1, M1, M2, Q1, Q2, R1, R12, R13, R14, R15, R2, R3, R4, S1**: One or more pins remained uncertain (?) — beep continuity to neighboring pads/rails

## SPICE Netlist
```spice
* SPICE Netlist: TCE3331 (reconstructed from PCB photographs)
* Source photos: 4 top, 3 bottom, 0 additional | Alignment: vertical
* DRAFT: verify component values, transistor pinouts, and copper traces with a DMM before use.
*
* UNRESOLVED: J1 GND VIN? n2? HDR3
* UNRESOLVED: IC1 n7? n8? n9? n10? n11? n12? n13? n14? n15? n16? n17? n18? n19? n20? n21? n22? AS-516
* UNRESOLVED: X_M1 n_i1? n_i2? n_i3? n_i4? n_i5? n_m1_6? n_m1_7? n_m1_8? n_m1_9? BUS1? MODULE10
* UNRESOLVED: X_M2 n_q1c? n_i5? n_i6? n_i7? n_m2_5? n_m2_6? n_m2_7? n_m2_8? n_q2c? BUS1? MODULE10
* UNRESOLVED: Q1 n_q1c? n_q1b? n_q1e? NPN_TO92
* UNRESOLVED: Q2 n_q2c? n_q2b? n_q2e? NPN
* UNRESOLVED: D1 n11? n15? 1N4148
* UNRESOLVED: R1 n2? n17? 220k
* UNRESOLVED: R2 n4? n18? 51k
* UNRESOLVED: R3 n10? n19? 2.2k
* UNRESOLVED: R4 n16? n20? 5.1k
R5 n_r5a n_r5b 33k
R6 n_r6a n_r6b 43k
R7 n_r7a n_r7b 1k
R8 n_r8a n_r8b 270k
R9 n_r9a n_r9b 47k
R10 n_r10a n_r10b 10k
R11 n_r11a n_r11b 22k
* UNRESOLVED: R12 n_r12a? n_r12b? 10k
* UNRESOLVED: R13 n_r13a? n_r13b? 10k
* UNRESOLVED: R14 n_r14a? n_r14b? 1k
* UNRESOLVED: R15 n_r15a? n_r15b? 4.7k
R16 n_r16a n_r16b 4.7k
* UNRESOLVED: C1 n7? n8? 100n
* UNRESOLVED: C2 n9? n10? 10n
* UNRESOLVED: C3 n11? n12? 10n
* UNRESOLVED: C4 n13? n14? 100n
C5 n_c5a n_c5b 0.01u
* UNRESOLVED: C6 n_c6a n_c6b 10n?
* UNRESOLVED: C7 n4? GND 220u
* UNRESOLVED: C8 n5? GND 100u
* UNRESOLVED: C9 n6? GND 47u
* UNRESOLVED: C10 n_r6b? BUS1? UNK
* UNRESOLVED: C11 n_c11p? GND? 47u
* UNRESOLVED: C12 n_c12p? GND? 10u
C13 n_c13p n_c13n 2.2u
* UNRESOLVED: S1 n_s1a n_s1b? n_s1c? SPDT
S2 n_s2a n_s2b n_s2c SPDT
* UNRESOLVED: JP1 n2? n16? 0
JP2 n_jp2a n_jp2b 0
W1 n_w1a n_w1b 0
.END
```

## Saved Artifacts
- `/System/Volumes/Data/Code/service-manual-reader/photo test/output_v2/_reconstructed/tce3331/_circuits/TCE3331.json`
- `/System/Volumes/Data/Code/service-manual-reader/photo test/output_v2/_reconstructed/tce3331/tce3331-netlist.cir`
- `/System/Volumes/Data/Code/service-manual-reader/photo test/output_v2/_reconstructed/tce3331/tce3331-schematic.svg`
- `/System/Volumes/Data/Code/service-manual-reader/photo test/output_v2/_reconstructed/tce3331/tce3331-schematic.png`
- `/System/Volumes/Data/Code/service-manual-reader/photo test/output_v2/_reconstructed/tce3331/tce3331-alignment.png`
- `/System/Volumes/Data/Code/service-manual-reader/photo test/output_v2/_reconstructed/tce3331/tce3331-report.md`
