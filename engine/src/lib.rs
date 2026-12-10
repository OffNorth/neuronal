//! Moteur en direct de l'IA neuronale (paper trading). L'entraînement reste en Python (neuronal/train.py) ;
//! ce moteur lit les poids exportés et refait exactement les mêmes calculs (vérifié par tests/parity.rs).
pub mod features;
pub mod http;
pub mod live;
pub mod markets;
pub mod net;
pub mod paper;
