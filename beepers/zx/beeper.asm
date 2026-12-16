; beeper.asm — Exercise 5.0: Eno State demo tune on a real ZX beeper
;
; The openDAW showcase tune (A minor arpeggio + bass + hat), ported to Z80.
;   - lead + bass : 2ch interleave engine (from 1.15)
;   - hat         : noise burst entry (LFSR, from the Engine 3 idea)
;
; Transposed UP 2 octaves vs the synth: the engine's period is one byte,
; so the lowest playable note is ~149 Hz (period 255). The synth's A2 is 110 Hz.
;
; Note table: 3 bytes per entry.
;   normal : duration, ch1 period (lead), ch2 period (bass)
;   noise  : 0xFE, burst length (outer loops), delay (>=1, bigger = darker)
;   end    : 0xFF
;
; Duplicate of beeper.asm — keep both in sync.

    ORG 0x8000

    ; load screen.scr into display memory
    LD      HL, scr_data
    LD      DE, $4000
    LD      BC, 6912
    LDIR

SENTINEL EQU 0xFF           ; end-of-table marker
NOISE    EQU 0xFE           ; noise-burst entry marker

; --- timing (one outer loop ~ 3.4 ms at ~46 T per inner iteration) ---
STEP     EQU 37             ; one 16th note at 120 BPM (~125 ms)
HITLEN   EQU 3              ; hat burst length (~16 ms)
HATSTEP  EQU STEP-5         ; note time left after a hat burst
HATDLY   EQU 1              ; hat delay (1 = brightest)
ENDLEN   EQU 150            ; final held chord (~0.5 s)

; --- pitches: period = 38043 / freq (= 1,750,000 / 46 / freq), rounded.
;     Kept under 65535 — pasmo wraps 16-bit, so 76086+f silently broke it. ---
LEAD_A4  EQU (38043+220)/440      ; 440 Hz
LEAD_C5  EQU (38043+261)/523      ; 523 Hz
LEAD_D5  EQU (38043+293)/587      ; 587 Hz
LEAD_E5  EQU (38043+329)/659      ; 659 Hz
LEAD_F5  EQU (38043+349)/698      ; 698 Hz
BASS_A3  EQU (38043+110)/220      ; 220 Hz
BASS_C4  EQU (38043+131)/262      ; 262 Hz
BASS_D4  EQU (38043+147)/294      ; 294 Hz

    ; --- main program ---

    DI                  ; disable interrupts
    LD IY, eno_tune     ; point to tune data
    CALL play_tune      ; play the tune, then return here
    HALT                ; done — CPU stops (DI active)

; =====================================================================
; play_tune — 2ch interleave engine + noise hits
;
; Entry: IY = note table (3-byte entries; 0xFF sentinel)
; Exit:  returns when sentinel reached
; Clobbers: A, B, C, D, E, H, L
;
; Registers (tone):  A speaker, B inner, C outer, D/E countdowns,
;                    H/L reloads, IY table pointer.
; Registers (noise): A output, B inner, C outer, D wait, E delay, L LFSR.
; =====================================================================

play_tune:

.next_note:
    PUSH AF             ; save speaker state
    LD A, (IY+0)        ; load duration byte from table
    CP SENTINEL         ; is it 0xFF?
    JR Z, .done         ; sentinel found — clean up and return
    CP NOISE            ; is it a noise burst?
    JR Z, .noise_hit    ; yes — play the hat
    LD C, A             ; C = outer duration counter
    LD D, (IY+1)        ; D = ch1 period countdown
    LD A, D             ; check for period 0 (rest)
    OR A
    JR NZ, .ch1_ok
    LD D, 255           ; period 0 → 255 (near-silent)
.ch1_ok:
    LD H, D             ; H = ch1 reload
    LD E, (IY+2)        ; E = ch2 period countdown
    LD A, E             ; check for period 0 (rest)
    OR A
    JR NZ, .ch2_ok
    LD E, 255           ; period 0 → 255 (near-silent)
.ch2_ok:
    LD L, E             ; L = ch2 reload
    LD B, 0             ; inner duration counter (0 = 256)
    POP AF              ; restore speaker state — no click between notes

.loop:
    ; --- channel 1 ---
    DEC D               ; ch1 countdown
    JR NZ, .skip_d      ; not zero — skip toggle
    LD D, H             ; reload ch1
    XOR 0x18            ; flip speaker (EAR+MIC)
    OUT (0xFE), A       ; output only when state changes
.skip_d:

    ; --- channel 2 ---
    DEC E               ; ch2 countdown
    JR NZ, .skip_e      ; not zero — skip toggle
    LD E, L             ; reload ch2
    XOR 0x18            ; flip speaker
    OUT (0xFE), A
.skip_e:

    ; --- duration tracking ---
    DJNZ .loop          ; 256 iterations not done — keep going
    DEC C               ; one group of 256 done (outer)
    JR NZ, .loop        ; more groups — keep going

.advance:
    INC IY              ; skip past 3-byte entry
    INC IY
    INC IY
    JR .next_note       ; load next note

; --- noise burst: 8-bit Galois LFSR (poly 0x1D) drives the EAR bit ---
.noise_hit:
    LD C, (IY+1)        ; C = burst length (outer loops)
    LD E, (IY+2)        ; E = wait delay per sample (>= 1)
    LD A, (noise_seed)  ; resume the LFSR where the last hit stopped
    LD L, A             ; L = LFSR state (never 0)
.nh_outer:
    LD B, 0             ; inner counter (0 = 256)
.nh_inner:
    LD A, L
    ADD A, A            ; shift left, bit 7 → carry
    JR NC, .nh_clear    ; no carry — skip feedback
    XOR 0x1D            ; feedback taps
.nh_clear:
    LD L, A             ; store new LFSR state
    AND 0x10            ; keep the EAR bit only
    OUT (0xFE), A       ; random square-ish hiss
    LD D, E             ; D = wait counter
.nh_wait:
    DEC D
    JR NZ, .nh_wait     ; delay sets the noise "pitch"
    DJNZ .nh_inner
    DEC C
    JR NZ, .nh_outer
    LD A, L
    LD (noise_seed), A  ; save LFSR for the next hit
    POP AF              ; balance the PUSH from .next_note
    JR .advance         ; next entry

.done:
    POP AF              ; balance the PUSH from .next_note
    RET

noise_seed:
    DB 0xA5             ; any non-zero value

; --- the tune: one bar = 16 sixteenths ---
;   lead: A C E C | A C E C | D F D F | C E C A
;   bass: A (steps 0-7), D (8-11), C (12-15)
;   hat : steps 2, 6, 10, 14, 15

eno_tune:
    ; 4 bars, then a held A minor chord
    ; --- bar 1 ---
    DB STEP,LEAD_A4,BASS_A3         ; step  0: A4 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  1: C5 / A3
    DB NOISE,HITLEN,HATDLY            ; step  2: hat
    DB HATSTEP,LEAD_E5,BASS_A3      ; step  2: E5 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  3: C5 / A3
    DB STEP,LEAD_A4,BASS_A3         ; step  4: A4 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  5: C5 / A3
    DB NOISE,HITLEN,HATDLY            ; step  6: hat
    DB HATSTEP,LEAD_E5,BASS_A3      ; step  6: E5 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  7: C5 / A3
    DB STEP,LEAD_D5,BASS_D4         ; step  8: D5 / D4
    DB STEP,LEAD_F5,BASS_D4         ; step  9: F5 / D4
    DB NOISE,HITLEN,HATDLY            ; step 10: hat
    DB HATSTEP,LEAD_D5,BASS_D4      ; step 10: D5 / D4
    DB STEP,LEAD_F5,BASS_D4         ; step 11: F5 / D4
    DB STEP,LEAD_C5,BASS_C4         ; step 12: C5 / C4
    DB STEP,LEAD_E5,BASS_C4         ; step 13: E5 / C4
    DB NOISE,HITLEN,HATDLY            ; step 14: hat
    DB HATSTEP,LEAD_C5,BASS_C4      ; step 14: C5 / C4
    DB NOISE,HITLEN,HATDLY            ; step 15: hat
    DB HATSTEP,LEAD_A4,BASS_C4      ; step 15: A4 / C4
    ; --- bar 2 ---
    DB STEP,LEAD_A4,BASS_A3         ; step  0: A4 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  1: C5 / A3
    DB NOISE,HITLEN,HATDLY            ; step  2: hat
    DB HATSTEP,LEAD_E5,BASS_A3      ; step  2: E5 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  3: C5 / A3
    DB STEP,LEAD_A4,BASS_A3         ; step  4: A4 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  5: C5 / A3
    DB NOISE,HITLEN,HATDLY            ; step  6: hat
    DB HATSTEP,LEAD_E5,BASS_A3      ; step  6: E5 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  7: C5 / A3
    DB STEP,LEAD_D5,BASS_D4         ; step  8: D5 / D4
    DB STEP,LEAD_F5,BASS_D4         ; step  9: F5 / D4
    DB NOISE,HITLEN,HATDLY            ; step 10: hat
    DB HATSTEP,LEAD_D5,BASS_D4      ; step 10: D5 / D4
    DB STEP,LEAD_F5,BASS_D4         ; step 11: F5 / D4
    DB STEP,LEAD_C5,BASS_C4         ; step 12: C5 / C4
    DB STEP,LEAD_E5,BASS_C4         ; step 13: E5 / C4
    DB NOISE,HITLEN,HATDLY            ; step 14: hat
    DB HATSTEP,LEAD_C5,BASS_C4      ; step 14: C5 / C4
    DB NOISE,HITLEN,HATDLY            ; step 15: hat
    DB HATSTEP,LEAD_A4,BASS_C4      ; step 15: A4 / C4
    ; --- bar 3 ---
    DB STEP,LEAD_A4,BASS_A3         ; step  0: A4 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  1: C5 / A3
    DB NOISE,HITLEN,HATDLY            ; step  2: hat
    DB HATSTEP,LEAD_E5,BASS_A3      ; step  2: E5 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  3: C5 / A3
    DB STEP,LEAD_A4,BASS_A3         ; step  4: A4 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  5: C5 / A3
    DB NOISE,HITLEN,HATDLY            ; step  6: hat
    DB HATSTEP,LEAD_E5,BASS_A3      ; step  6: E5 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  7: C5 / A3
    DB STEP,LEAD_D5,BASS_D4         ; step  8: D5 / D4
    DB STEP,LEAD_F5,BASS_D4         ; step  9: F5 / D4
    DB NOISE,HITLEN,HATDLY            ; step 10: hat
    DB HATSTEP,LEAD_D5,BASS_D4      ; step 10: D5 / D4
    DB STEP,LEAD_F5,BASS_D4         ; step 11: F5 / D4
    DB STEP,LEAD_C5,BASS_C4         ; step 12: C5 / C4
    DB STEP,LEAD_E5,BASS_C4         ; step 13: E5 / C4
    DB NOISE,HITLEN,HATDLY            ; step 14: hat
    DB HATSTEP,LEAD_C5,BASS_C4      ; step 14: C5 / C4
    DB NOISE,HITLEN,HATDLY            ; step 15: hat
    DB HATSTEP,LEAD_A4,BASS_C4      ; step 15: A4 / C4
    ; --- bar 4 ---
    DB STEP,LEAD_A4,BASS_A3         ; step  0: A4 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  1: C5 / A3
    DB NOISE,HITLEN,HATDLY            ; step  2: hat
    DB HATSTEP,LEAD_E5,BASS_A3      ; step  2: E5 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  3: C5 / A3
    DB STEP,LEAD_A4,BASS_A3         ; step  4: A4 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  5: C5 / A3
    DB NOISE,HITLEN,HATDLY            ; step  6: hat
    DB HATSTEP,LEAD_E5,BASS_A3      ; step  6: E5 / A3
    DB STEP,LEAD_C5,BASS_A3         ; step  7: C5 / A3
    DB STEP,LEAD_D5,BASS_D4         ; step  8: D5 / D4
    DB STEP,LEAD_F5,BASS_D4         ; step  9: F5 / D4
    DB NOISE,HITLEN,HATDLY            ; step 10: hat
    DB HATSTEP,LEAD_D5,BASS_D4      ; step 10: D5 / D4
    DB STEP,LEAD_F5,BASS_D4         ; step 11: F5 / D4
    DB STEP,LEAD_C5,BASS_C4         ; step 12: C5 / C4
    DB STEP,LEAD_E5,BASS_C4         ; step 13: E5 / C4
    DB NOISE,HITLEN,HATDLY            ; step 14: hat
    DB HATSTEP,LEAD_C5,BASS_C4      ; step 14: C5 / C4
    DB NOISE,HITLEN,HATDLY            ; step 15: hat
    DB HATSTEP,LEAD_A4,BASS_C4      ; step 15: A4 / C4
    ; --- final chord: A4 over A3 ---
    DB ENDLEN,LEAD_A4,BASS_A3
    DB SENTINEL

scr_data:
    INCBIN "screen.scr"
