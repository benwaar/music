#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod tone_1ch;
pub mod tone_2ch;
pub mod tone_duty;
pub mod noise;
pub mod synthesis;
#[cfg(feature = "wav")]
pub mod wav;
