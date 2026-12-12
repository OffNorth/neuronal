//! Moteur en direct de « règle + ajustement IA » (paper trading). L'entraînement reste en Python
//! (neuronal/swing_train.py) ; ce moteur lit le modèle exporté et refait exactement les mêmes calculs (tests/swing.rs).
pub mod book;
pub mod http;
pub mod live;
pub mod markets;
pub mod news;
pub mod swing;
pub mod tom;
pub mod viz;
