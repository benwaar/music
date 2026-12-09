; accent_scale.asm — accented D major scale
; Engine 4, Part C: Synthesis & Effects
;
; Algorithm:
;   Note table with 3-byte entries: (duration, period, accent_mask).
;   accent_mask is either 0x18 (EAR+MIC = loud) or 0x10 (EAR only = quiet).
;   XOR with the mask on every toggle — same frequency, different amplitude.
;   Alternates loud/quiet across the scale for a natural accent pattern.
;
; Registers:
;   IY = note table pointer (3 bytes per note)
;   C  = duration counter (outer loops)
;   E  = period
;   L  = accent mask (0x18 or 0x10)
;   D  = period countdown
;   B  = half-cycle counter (0 → 256)
;   A  = speaker XOR state

    ORG     0x8000
    DI
    LD      IY, NOTE_TABLE
    CALL    play_tune
    JR      $

play_tune:
    LD      A, (IY)         ; check sentinel
    CP      0xFF
    RET     Z               ; done

    LD      C, (IY)         ; duration (outer loop count)
    LD      E, (IY+1)       ; period
    LD      L, (IY+2)       ; accent mask: 0x18 (loud) or 0x10 (quiet)
    XOR     A               ; clear speaker state

note_loop:
    LD      B, 0            ; 256 half-cycles per outer step

tone_acc:
    LD      D, E            ; reload period counter
acc_inner:
    DEC     D               ; 4T
    NOP                     ; 4T
    NOP                     ; 4T
    JR      NZ, acc_inner   ; 12T (taken) / 7T (fall)
    XOR     L               ; toggle with accent mask (loud or quiet)
    OUT     (0xFE), A       ; drive speaker
    DJNZ    tone_acc

    DEC     C
    JR      NZ, note_loop

    ; advance to next note (3 bytes per entry)
    INC     IY
    INC     IY
    INC     IY
    JR      play_tune

; Note table: (duration, period, accent_mask)
; D major scale — ascending then descending, alternating loud/quiet.
; Period formula: freq ≈ 3,500,000 / (2 × period × ~40T)
; (accent mask is XOR target: 0x18 = EAR+MIC loud, 0x10 = EAR only quiet)
NOTE_TABLE:
    DEFB    3, 248, 0x18    ; D4  (~294 Hz) loud
    DEFB    3, 221, 0x10    ; E4  (~330 Hz) quiet
    DEFB    3, 197, 0x18    ; F#4 (~370 Hz) loud
    DEFB    3, 186, 0x10    ; G4  (~392 Hz) quiet
    DEFB    3, 166, 0x18    ; A4  (~440 Hz) loud
    DEFB    3, 148, 0x10    ; B4  (~494 Hz) quiet
    DEFB    3, 132, 0x18    ; C#5 (~554 Hz) loud
    DEFB    6, 124, 0x10    ; D5  (~587 Hz) quiet (held)
    DEFB    3, 124, 0x18    ; D5  loud
    DEFB    3, 132, 0x10    ; C#5 quiet
    DEFB    3, 148, 0x18    ; B4  loud
    DEFB    3, 166, 0x10    ; A4  quiet
    DEFB    3, 186, 0x18    ; G4  loud
    DEFB    3, 197, 0x10    ; F#4 quiet
    DEFB    3, 221, 0x18    ; E4  loud
    DEFB    6, 248, 0x10    ; D4  quiet (held)
    DEFB    0xFF            ; sentinel
