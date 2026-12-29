"""HAWM: the DreamerV3 world model of rssm.dv3 with a factorized stochastic latent after Leroy-Stone (2026), and its
two-module variants.

  rssm.hawm.rssm   FactorisedRSSM (HAWM, --model hawm): rssm.dv3.RSSMv3 with ONE shared recurrent state (block GRU
                   2048) and two stochastic factors z_env (32 x 16) and z_team (8 x 16), each with its own posterior q(z | h, e) and prior
                   p(z | h); per-factor KL with its own free nats.
  rssm.hawm.model  HAWMWorldModel (encoder, FactorisedRSSM, decoder on [h, z_env], reward head on [h, z_env, z_team],
                   ToM head on z_team) and SliceInput (a head that reads one slice of the feature), used also for the
                   actor / critic of the internal ablation --ac-input env ([h, z_env]; not reported).
  rssm.hawm.modular  ModularRSSM: two recurrent modules (env, team); HAWM-Coupled (--model hawmmod) and
                   HAWM-Decoupled (--model hawmind).
  rssm.hawm.modsep   HAWM-Coupled with the observation split between the modules (HAWM-Coupled-Separated,
                   --model hawmmodsep; a supplementary variant).
  rssm.hawm.indsep   HAWM-Separated (--model hawmindsep): modsep with HAWM-Decoupled's masked cross-conditioning.

Everything else -- core, encoder, decoder, heads, losses (wm_loss, imag_loss, repl_loss), imagination, replay,
collector, optimizer, trainer -- is rssm.dv3's, unchanged; the trainer selects the model with --model (default "wm": a
joint-action world model with a teammate head on the full state, an internal variant not reported; the reported WM is
--model wmdv3).
"""
