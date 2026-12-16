import {BoxSchema} from "@opendaw/lib-box-forge"
import {Pointers} from "@opendaw/studio-enums"
import {ParameterPointerRules, UnipolarConstraints} from "../../std/Defaults"
import {DeviceFactory} from "../../std/DeviceFactory"

export const EnoStateDeviceBox: BoxSchema<Pointers> = DeviceFactory.createInstrument("EnoStateDeviceBox", "notes", {
    10: {
        type: "int32", name: "engine", pointerRules: ParameterPointerRules,
        value: 0, constraints: {values: [0, 1, 2, 3]}, unit: ""
    },
    11: {
        type: "float32", name: "duty", pointerRules: ParameterPointerRules,
        value: 0.5, ...UnipolarConstraints
    },
    12: {
        type: "float32", name: "noise-pitch", pointerRules: ParameterPointerRules,
        value: 0.1, ...UnipolarConstraints
    },
    13: {
        type: "float32", name: "lfo-depth", pointerRules: ParameterPointerRules,
        value: 0.2, ...UnipolarConstraints
    },
    14: {
        type: "float32", name: "lfo-speed", pointerRules: ParameterPointerRules,
        value: 0.4, ...UnipolarConstraints
    },
    15: {
        type: "int32", name: "mode", pointerRules: ParameterPointerRules,
        value: 0, constraints: {values: [0, 1]}, unit: ""
    },
    16: {
        type: "int32", name: "octave", pointerRules: ParameterPointerRules,
        value: 0, constraints: {min: -2, max: 2}, unit: "oct"
    },
    17: {
        type: "float32", name: "tune", pointerRules: ParameterPointerRules,
        value: 0.0, constraints: {min: -100.0, max: 100.0, scaling: "linear"}, unit: "ct"
    },
    18: {
        type: "float32", name: "attack", pointerRules: ParameterPointerRules,
        value: 0.003, constraints: {min: 0.001, max: 5.0, scaling: "exponential"}, unit: "s"
    },
    19: {
        type: "float32", name: "decay", pointerRules: ParameterPointerRules,
        value: 0.1, constraints: {min: 0.001, max: 5.0, scaling: "exponential"}, unit: "s"
    },
    20: {
        type: "float32", name: "sustain", pointerRules: ParameterPointerRules,
        value: 1.0, ...UnipolarConstraints
    },
    21: {
        type: "float32", name: "release", pointerRules: ParameterPointerRules,
        value: 0.01, constraints: {min: 0.001, max: 5.0, scaling: "exponential"}, unit: "s"
    },
    22: {
        type: "int32", name: "voicing", pointerRules: ParameterPointerRules,
        value: 0, constraints: {values: [0, 1]}, unit: ""
    },
    23: {
        type: "float32", name: "glide", pointerRules: ParameterPointerRules,
        value: 0.0, constraints: {min: 0.0, max: 1.0, scaling: "linear"}, unit: "s"
    }
})
