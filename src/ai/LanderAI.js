import * as tf from '@tensorflow/tfjs';
import LanderPhysics, { actionToDiscrete } from '../LanderPhysics.js';

/**
 * Actor-Critic (policy + value) controller for Lunar Lander.
 * 8-dim state (dx, dy, vx, vy, sin(angle), cos(angle), vAngle, fuel) -> hidden -> 
 *   policy (6 actions) + value head.
 *
 * Key upright improvements:
 *   - sin/cos(angle) in state for smooth rotation learning
 *   - Heavily shaped rewards for low |angle| (stronger when low altitude)
 *   - Upright safety override in live control (forces corrective left/right thruster when tilted)
 *   - Angular velocity penalty + recovery bonus in rewards
 *   - Curriculum + critic baseline help the agent learn stable orientation early
 */
export class LanderAI {
  constructor(opts = {}) {
    this.hiddenSize = opts.hiddenSize ?? 32;
    this.learningRate = opts.learningRate ?? 0.008;
    this.gamma = opts.gamma ?? 0.99;
    this.gaeLambda = opts.gaeLambda ?? 0.95; // GAE lambda for lower-variance advantages (0 = 1-step TD, 1 = MC)
    this.entropyCoef = opts.entropyCoef ?? 0.02;
    this.valueCoef = opts.valueCoef ?? 0.5; // weight for critic loss
    this.durationOptions = [1, 2, 3, 5, 8, 12]; // possible hold lengths in frames for thrust/rotation to allow sustained thrust
    this.numDurations = this.durationOptions.length;
    this.model = null;
    this.optimizer = null;
    this.actionSize = 6; // 0..5
    this.lastLoss = null;

    // For live play hold logic (so AI can sustain thrust instead of flickering)
    this._holdRemaining = 0;
    this._heldAction = 0;

    // For preventing "only travel one direction" bias in live control
    this._consecSameSide = 0;
    this._lastDxSign = 0;

    // For human imitation learning
    this.isRecordingHuman = false;
    this.humanDemos = [];
  }

  async init() {
    // Actor-Critic model: shared backbone + policy head (logits) + duration head + value head (scalar)
    const input = tf.input({ shape: [8] });

    // Store layer instances so we can selectively apply only the heads needed
    // for a given loss (policy+value vs duration). This prevents operating on
    // mismatched head shapes (e.g. 6 vs 1) in the same tape/grads computation
    // and ensures correct per-variable gradient shapes for Adam.
    this.h1Layer = tf.layers.dense({
      units: this.hiddenSize,
      activation: 'relu',
      kernelInitializer: 'glorotNormal'
    });
    this.h2Layer = tf.layers.dense({
      units: this.hiddenSize,
      activation: 'relu',
      kernelInitializer: 'glorotNormal'
    });
    this.policyLayer = tf.layers.dense({
      units: this.actionSize,
      activation: 'linear',
      name: 'policy_logits'
    });
    this.durationLayer = tf.layers.dense({
      units: this.numDurations,
      activation: 'linear',
      name: 'duration_logits'
    });
    this.valueLayer = tf.layers.dense({
      units: 1,
      activation: 'linear',
      name: 'value'
    });

    const h1 = this.h1Layer.apply(input);
    const h2 = this.h2Layer.apply(h1);
    const policyLogits = this.policyLayer.apply(h2);
    const durationLogits = this.durationLayer.apply(h2);
    const value = this.valueLayer.apply(h2);

    this.model = tf.model({ inputs: input, outputs: [policyLogits, durationLogits, value] });

    this.optimizer = tf.train.adam(this.learningRate);

    // Warm up heads (policy, duration, value)
    const dummy = tf.zeros([1, 8]);
    const [p, d, v] = this.model.predict(dummy);
    p.dispose();
    d.dispose();
    v.dispose();
    dummy.dispose();

    // Force CPU backend for this tiny policy network.
    // WebGL has very high per-call overhead for batch-1 inference + dataSync on a <3k param net.
    // CPU (plain JS tensors) is dramatically faster here because we do hundreds of tiny
    // forward passes per episode during training data collection.
    await tf.setBackend('cpu');
    await tf.ready();
    return this;
  }

  dispose() {
    if (this.model) this.model.dispose();
    this.model = null;
  }

  // Internal: sample both the base action and a duration (hold length) from the model.
  // Returns {action, hold}
  _samplePolicyAndDuration(stateArr, info = null, explorationEps = 0.06, isTrainingCollection = false) {
    return tf.tidy(() => {
      const input = tf.tensor2d([stateArr], [1, 8]);
      const outputs = this.model.predict(input); // [policyLogits, durationLogits, value]
      const logits = outputs[0];
      const durLogits = outputs[1];
      const valueOut = outputs[2];
      valueOut.dispose();

      // --- Policy (action) sampling ---
      // Use tf.multinomial (operates on logits) so we only ever sync a single integer
      // instead of the full probability distribution. Much cheaper dataSync for tiny actions.
      const eps = (info && (info.landed || info.crashed)) ? 0 : explorationEps;
      let action = 0;

      if (Math.random() < eps) {
        action = Math.floor(Math.random() * this.actionSize);
      } else {
        // multinomial expects unnormalized logits; it does the softmax internally.
        const sampled = tf.multinomial(logits, 1); // shape [1]
        action = sampled.dataSync()[0] | 0;
        // sampled is disposed by tidy
      }

      // --- Duration sampling (for sustained thrust / "thruster length") ---
      const durSampled = tf.multinomial(durLogits, 1);
      let durIdx = durSampled.dataSync()[0] | 0;
      let hold = this.durationOptions[durIdx];

      // During *training data collection only*, gently bias towards longer holds
      // when the action includes main thrust *and* the lander is falling.
      // Combined with the per-step sustained-thrust bonus in the reward, this
      // helps the duration head learn to select longer holds on thrust actions
      // (without ever changing the number of duration outputs / head size).
      if (isTrainingCollection && info && info.vy > 0.4) {
        const actionIncludesThrust = [1, 4, 5].includes(action);
        if (actionIncludesThrust) {
          // Bias probability towards higher (longer) duration indices
          const bias = Math.floor(this.numDurations * 0.4);
          durIdx = Math.max(durIdx, Math.min(this.numDurations - 1, durIdx + bias));
          hold = this.durationOptions[durIdx];
        }
      }

      // logits, durLogits, input etc. are disposed automatically by the surrounding tf.tidy

      // Upright safety filter (only for live / non-training collection).
      // This runs at decision time (when a new macro action+hold is chosen).
      if (!isTrainingCollection && info && typeof info.angle === 'number') {
        const rawAngle = info.angle;
        const absA = Math.abs(rawAngle);
        const tiltThreshold = 0.22;

        // Small-to-moderate tilt: choose corrective rotation, but only when not already recovering
        // with good angular velocity. This prevents rocking/oscillation while still stopping
        // dangerous tilts. The per-frame logic in getAction provides the continuous safety net.
        if (absA > tiltThreshold) {
          if (this._shouldForceUprightCorrection(rawAngle, info && info.vAngle)) {
            const corrective = rawAngle > 0 ? 2 /* left */ : 3 /* right */;
            action = corrective;
            hold = Math.max(2, Math.min(4, hold)); // prefer shorter holds for precision
          }
        }

        // Hard safety: NEVER use main thruster (or any thrust combo) when inverted
        // (pointing at or toward the ground). When cos(angle) <= 0.15 the thrust
        // vector has almost no upward component — firing the engine would accelerate
        // the lander toward the ground or add dangerous horizontal speed.
        // Force a pure rotation corrective action instead.
        const cosA = Math.cos(rawAngle);
        if (cosA <= 0.15) {
          const corrective = rawAngle > 0 ? 2 : 3;
          action = corrective; // 2 or 3 = rotation only, explicitly no thrust (not 1/4/5)
          hold = Math.max(3, Math.min(8, hold));
        }

        // Live altitude safety: prevent "long press" via the duration head (holds up to 12)
        // when the lander is high up. Sustained main thrust at low y (high altitude) with
        // upward or low vy can accelerate the lander off the top of the screen (y clamp at 30).
        // We cap hold duration on thrust actions for live control only.
        if (!isTrainingCollection && info && typeof info.y === 'number') {
          const isHigh = info.y < 100;
          const isVeryHigh = info.y < 60;
          const actionIncludesThrust = [1, 4, 5].includes(action);
          if (actionIncludesThrust) {
            if (isVeryHigh) {
              hold = Math.min(hold, 1); // minimal sustained thrust at extreme height
            } else if (isHigh) {
              hold = Math.min(hold, 2); // short bursts only when high
            }
          }
        }

        // Fuel conservation safety (live control only): prevent the AI from burning
        // through fuel with repeated thrusting while never getting into a landing
        // configuration and then running out of fuel (unable to brake).
        // When fuel is low, only permit main thrust if we are low enough, falling
        // dangerously, and close enough to the pad to justify the final burn.
        if (!isTrainingCollection && info && typeof info.fuel === 'number' && typeof info.y === 'number') {
          if (info.fuel < 100) {
            const actionIncludesThrust = [1, 4, 5].includes(action);
            if (actionIncludesThrust) {
              const groundY = 540;
              const padX = 400;
              const heightAboveGround = groundY - info.y;
              const dx = Math.abs((info.x || padX) - padX);
              const vy = info.vy || 0;
              const needsLandingBurn = heightAboveGround < 140 && vy > 0.35 && dx < 90;
              if (!needsLandingBurn) {
                if (action === 1) action = 0;
                else if (action === 4) action = 2;
                else if (action === 5) action = 3;
                hold = Math.min(hold, 1);
              }
            }
          }
        }

        // Avoid thrusting while moving upward (vy < 0). Thrusting when already ascending
        // wastes fuel, sends the lander higher (often toward screen exit), and makes
        // controlled descent/landing much harder. This makes such behavior much less
        // likely in live control.
        if (!isTrainingCollection && info && typeof info.vy === 'number') {
          if (info.vy < -0.1) {
            const actionIncludesThrust = [1, 4, 5].includes(action);
            if (actionIncludesThrust) {
              if (action === 1) action = 0;
              else if (action === 4) action = 2;
              else if (action === 5) action = 3;
              hold = Math.min(hold, 1);
            }
          }
        }

        // Prevent one-direction bias at decision time: if far on one side, bias the
        // sampled action/hold toward the corrective rotation to cross center.
        if (!isTrainingCollection && info && typeof info.x === 'number') {
          const dx = info.x - 400;
          const sign = dx > 0 ? 1 : (dx < 0 ? -1 : 0);
          if (sign !== 0 && Math.abs(dx) > 100) {
            const corrective = sign > 0 ? 2 : 3;
            const isAlreadyCorrective = (sign > 0 && (action === 2 || action === 4)) ||
                                        (sign < 0 && (action === 3 || action === 5));
            if (!isAlreadyCorrective) {
              action = corrective;
              hold = Math.max(2, Math.min(4, hold));
            }
          }
        }

        // Prevent hovering too high then falling/dropping onto the pad.
        // When too high (very low y), disable main thrust entirely in live control.
        // This stops the AI from maintaining a high hover (using thrust to stay up)
        // and then releasing to "float" or fall from too high, which usually results
        // in uncontrolled high-speed descent and crash. Gravity will naturally bring
        // it down to a controllable altitude.
        if (!isTrainingCollection && info && typeof info.y === 'number') {
          if (info.y < 120) {
            const actionIncludesThrust = [1, 4, 5].includes(action);
            if (actionIncludesThrust) {
              if (action === 1) action = 0;
              else if (action === 4) action = 2;
              else if (action === 5) action = 3;
              hold = Math.min(hold, 1);
            }
          }
        }
      }

      return { action, hold };
    });
  }

  // Helper for live upright safety: decides whether to force a corrective rotation thruster.
  // The key improvement for precision (no rocking): if the lander already has angular velocity
  // in the direction that reduces |angle|, we skip forcing extra correction. This prevents
  // over-correction and the resulting left-right rocking/oscillation around upright.
  // We still force for very large tilts to guarantee we don't tip over.
  _shouldForceUprightCorrection(rawAngle, vAngle) {
    const absA = Math.abs(rawAngle);
    const tiltThreshold = 0.22;
    if (absA <= tiltThreshold) return false;

    // For dangerous large tilts, always correct aggressively (safety > precision)
    if (absA > 0.8) return true;

    // Moderate tilt: only force correction if we are *not* already rotating back toward zero
    // with meaningful speed. This damps the motion instead of banging it back and forth.
    const desiredVSign = rawAngle > 0 ? -1 : 1;
    const hasGoodRecovery = typeof vAngle === 'number' &&
      Math.sign(vAngle) === desiredVSign &&
      Math.abs(vAngle) > 0.0015;
    return !hasGoodRecovery;
  }

  // Returns action index 0-5.
  // For live play (!isTrainingCollection) it automatically holds the sampled action+duration
  // for multiple calls/frames. This lets the AI learn and execute sustained thrust instead of
  // short flickers that don't slow the descent enough.
  getAction(stateArr, info = null, explorationEps = 0.06, isTrainingCollection = false) {
    if (!this.model) return 0;

    let action;

    // Live hold logic: return the held action while it lasts (for player-visible AI control and eval)
    if (!isTrainingCollection && this._holdRemaining > 0) {
      this._holdRemaining--;
      action = this._heldAction;
    } else {
      const macro = this._samplePolicyAndDuration(stateArr, info, explorationEps, isTrainingCollection);
      action = macro.action;
      if (!isTrainingCollection) {
        this._heldAction = action;
        this._holdRemaining = macro.hold - 1; // current frame consumes one
      }
    }

    // Per-frame live safety (the exact path used by GameScene when the player has
    // given control to the AI via "AI Control" or SPACE).
    // Velocity-aware correction: we only force the thruster when the current angular
    // velocity is not already bringing the lander back upright. This eliminates the
    // rocking/oscillating behavior while still providing strong protection against tipping.
    if (!isTrainingCollection && info && typeof info.angle === 'number') {
      const rawAngle = info.angle;
      const vAngle = info.vAngle;
      const absA = Math.abs(rawAngle);
      const tiltThreshold = 0.22;
      const cosA = Math.cos(rawAngle);

      if (absA > tiltThreshold) {
        if (this._shouldForceUprightCorrection(rawAngle, vAngle)) {
          const corrective = rawAngle > 0 ? 2 : 3;
          action = corrective;
          this._heldAction = corrective;
          // Shorter holds near the threshold or when some velocity exists => higher precision
          const maxH = (absA < 0.4 && Math.abs(vAngle || 0) > 0.0005) ? 2 : 3;
          if (this._holdRemaining > maxH) this._holdRemaining = maxH;
        }
      } else if (cosA <= 0.15) {
        // Hard inverted: always force (safety critical)
        const corrective = rawAngle > 0 ? 2 : 3;
        action = corrective;
        this._heldAction = corrective;
        if (this._holdRemaining > 3) this._holdRemaining = 3;
      }
    }

    // Per-frame high-altitude safety: even if a long thrust hold was previously
    // decided, while the lander is high we cap (or kill) the remaining hold on
    // thrust actions. This ensures the AI cannot "long press" thrust long enough
    // to take off and exit the top of the screen (physics clamps y at 30).
    if (!isTrainingCollection && info && typeof info.y === 'number' && this._holdRemaining > 0) {
      const isHigh = info.y < 100;
      const isVeryHigh = info.y < 60;
      const heldIncludesThrust = [1, 4, 5].includes(this._heldAction);
      if (heldIncludesThrust && isHigh) {
        const maxHold = isVeryHigh ? 1 : 2;
        if (this._holdRemaining > maxHold) {
          this._holdRemaining = maxHold;
        }
        // At extreme height or with strong upward velocity, cut thrust entirely
        // for this frame to guarantee no more upward acceleration from the AI.
        if (isVeryHigh || (typeof info.vy === 'number' && info.vy < -0.3)) {
          action = 0;
          this._heldAction = 0;
          this._holdRemaining = 0;
        }
      }
    }

    // Per-frame fuel conservation: even mid-hold, if fuel drops low, stop thrusting
    // unless we are in a position that requires a landing burn. This directly prevents
    // the failure mode of over-using thrusters, never landing, and running out of fuel.
    if (!isTrainingCollection && info && typeof info.fuel === 'number' && typeof info.y === 'number') {
      if (info.fuel < 100) {
        const heldIncludesThrust = [1, 4, 5].includes(this._heldAction);
        if (heldIncludesThrust) {
          const groundY = 540;
          const padX = 400;
          const heightAboveGround = groundY - info.y;
          const dx = Math.abs((info.x || padX) - padX);
          const vy = info.vy || 0;
          const needsLandingBurn = heightAboveGround < 140 && vy > 0.35 && dx < 90;
          if (!needsLandingBurn) {
            // kill the thrust part of the current action/hold
            if (action === 1) action = 0;
            else if (action === 4) action = 2;
            else if (action === 5) action = 3;
            this._heldAction = action;
            this._holdRemaining = 0;
          }
        }
      }
    }

    // Per-frame safety: make thrusting while moving upward (vy < 0) much less likely.
    // If the AI is already ascending, firing main thrust accelerates it further up,
    // wasting fuel and often causing it to exit the top of the screen or lose control
    // for landing. We strip thrust (but preserve any corrective rotation) in live control.
    if (!isTrainingCollection && info && typeof info.vy === 'number') {
      if (info.vy < -0.1) {
        const heldIncludesThrust = [1, 4, 5].includes(this._heldAction);
        if (heldIncludesThrust || [1, 4, 5].includes(action)) {
          // remove thrust component
          if (action === 1) action = 0;
          else if (action === 4) action = 2;
          else if (action === 5) action = 3;
          this._heldAction = action;
          this._holdRemaining = 0;
        }
      }
    }

    // Per-frame: when too high (low y), strip thrust. This prevents the AI from
    // hovering/maintaining high altitude with thrust and then dropping from too
    // high ("floating" onto the pad from dangerous height, usually causing crash).
    // With thrust disabled high up, gravity naturally descends the lander to a
    // safer altitude where controlled approach is possible.
    if (!isTrainingCollection && info && typeof info.y === 'number') {
      if (info.y < 120) {
        const heldIncludesThrust = [1, 4, 5].includes(this._heldAction);
        if (heldIncludesThrust || [1, 4, 5].includes(action)) {
          if (action === 1) action = 0;
          else if (action === 4) action = 2;
          else if (action === 5) action = 3;
          this._heldAction = action;
          this._holdRemaining = 0;
        }
      }
    }

    // Prevent "only travel one direction" bias in live control.
    // If the lander stays on one side of the pad (consistent dx sign) for too long,
    // force a corrective rotation to make it cross the center. This stops the AI
    // from learning/exhibiting a persistent one-sided travel behavior.
    if (!isTrainingCollection && info && typeof info.x === 'number') {
      const dx = info.x - 400; // pad centered at 400
      const sign = dx > 0 ? 1 : (dx < 0 ? -1 : 0);
      if (sign !== 0) {
        if (sign === this._lastDxSign) {
          this._consecSameSide++;
        } else {
          this._consecSameSide = 1;
          this._lastDxSign = sign;
        }
        if (this._consecSameSide > 60) {
          // force rotation toward the opposite side / center
          const corrective = sign > 0 ? 2 : 3; // right side -> left rotation, etc.
          action = corrective;
          this._heldAction = corrective;
          this._holdRemaining = 3;
          this._consecSameSide = 0;
        }
      } else {
        this._consecSameSide = 0;
      }
    }

    return action;
  }

  // For training data collection: always get a fresh decision with explicit hold length.
  // The caller (runEpisode) will manually apply the action for 'hold' frames.
  getMacroAction(stateArr, info = null, explorationEps = 0.06) {
    return this._samplePolicyAndDuration(stateArr, info, explorationEps, true);
  }

  // === Human imitation learning support ===
  startRecordingHuman() {
    this.isRecordingHuman = true;
    if (!this.humanDemos) this.humanDemos = [];
  }

  stopRecordingHuman() {
    this.isRecordingHuman = false;
  }

  recordHumanAction(state, action, hold) {
    if (!this.isRecordingHuman) return;
    if (!this.humanDemos) this.humanDemos = [];
    this.humanDemos.push({
      state: state.slice ? state.slice() : state,
      action: action,
      hold: hold
    });
  }

  clearHumanDemos() {
    this.humanDemos = [];
  }

  async imitateHuman(numEpochs = 100) {
    if (!this.humanDemos || this.humanDemos.length === 0) {
      console.warn('No human demos to imitate');
      return;
    }
    if (!this.model) await this.init();

    if (tf.getBackend() !== 'cpu') {
      await tf.setBackend('cpu');
      await tf.ready();
    }

    console.log(`Starting imitation on ${this.humanDemos.length} demos for ${numEpochs} epochs`);

    for (let epoch = 0; epoch < numEpochs; epoch++) {
      const batchSize = Math.min(32, this.humanDemos.length);
      const batch = [];
      for (let i = 0; i < batchSize; i++) {
        batch.push(this.humanDemos[Math.floor(Math.random() * this.humanDemos.length)]);
      }

      const xs = tf.tensor2d(batch.map(d => d.state), [batchSize, 8]);
      const actionOneHot = tf.oneHot(tf.tensor1d(batch.map(d => d.action), 'int32'), this.actionSize);

      // Map hold to closest duration index
      const durIndices = batch.map(d => {
        let bestIdx = 0;
        let bestDiff = Infinity;
        for (let j = 0; j < this.durationOptions.length; j++) {
          const diff = Math.abs(this.durationOptions[j] - d.hold);
          if (diff < bestDiff) {
            bestDiff = diff;
            bestIdx = j;
          }
        }
        return bestIdx;
      });
      const durOneHot = tf.oneHot(tf.tensor1d(durIndices, 'int32'), this.numDurations);

      const lossFn = () => {
        return tf.tidy(() => {
          // Selectively apply only policy + duration heads (shared backbone).
          // Never touch the value head here; avoids any cross-head shape issues
          // during this imitation update.
          const h1 = this.h1Layer.apply(xs);
          const h2 = this.h2Layer.apply(h1);
          const pLogits = this.policyLayer.apply(h2);
          const dLogits = this.durationLayer.apply(h2);
          const pLoss = tf.mean(tf.losses.softmaxCrossEntropy(actionOneHot, pLogits));
          const dLoss = tf.mean(tf.losses.softmaxCrossEntropy(durOneHot, dLogits));
          return tf.add(pLoss, tf.mul(0.5, dLoss));
        });
      };

      const grads = this.optimizer.computeGradients(lossFn);
      this.optimizer.applyGradients(grads.grads);
      Object.values(grads.grads).forEach(t => t.dispose());
      if (grads.value) grads.value.dispose();

      xs.dispose();
      actionOneHot.dispose();
      durOneHot.dispose();

      if (epoch % 25 === 0) {
        await new Promise(r => setTimeout(r, 0));
      }
    }

    console.log('Human imitation complete');
  }

  // Run one full episode headless and return trajectory + final outcome
  // Made async so we can yield periodically. This keeps the main thread (Phaser game loop + UI)
  // responsive so the visible lander continues animating while training happens "in the background".
  async runEpisode(maxSteps = 900, startState = null, forTraining = false, difficulty = 1.0) {
    const sim = new LanderPhysics();

    // Curriculum: difficulty ramps from easy (early training) to hard (full randomization)
    if (startState) {
      sim.reset(startState);
    } else {
      sim.reset({ training: forTraining, difficulty: forTraining ? difficulty : 1.0 });
    }

    // Per-micro-step collection for the main policy + value head (repeat action during holds)
    const states = [];
    const actions = [];
    const rewards = [];
    let totalR = 0;

    // Separate collection for the duration head (macro actions)
    // We record the state at decision time + which duration was chosen + the sum of rewards over the hold
    const durStates = [];
    const durChosen = [];
    const durSegmentRewards = [];

    const trainEps = forTraining ? 0.18 : 0.04;

    let prev = sim.getInfo();
    let holdRemaining = 0;
    let activeAction = 0;
    let currentDurIdx = -1;
    let segmentRewardSum = 0;
    let inSegment = false;

    for (let t = 0; t < maxSteps; t++) {
      const state = sim.getState();

      if (holdRemaining <= 0) {
        // Close previous duration segment if any
        if (inSegment && currentDurIdx >= 0) {
          durSegmentRewards[currentDurIdx] = segmentRewardSum;
          inSegment = false;
        }

        // Get a fresh macro decision (action + explicit hold length for sustained thrust)
        const macro = this.getMacroAction(state, prev, trainEps);
        activeAction = macro.action;
        holdRemaining = macro.hold;

        // Record the duration decision at the state where it was chosen
        durStates.push(state);
        const durIdx = this.durationOptions.indexOf(macro.hold);
        durChosen.push(durIdx >= 0 ? durIdx : 0);
        durSegmentRewards.push(0); // will fill at end of this segment
        currentDurIdx = durSegmentRewards.length - 1;
        segmentRewardSum = 0;
        inSegment = true;
      }

      // Apply the active (possibly held) action
      const actionObj = this._idxToAction(activeAction);
      sim.step(actionObj);

      const r = sim.computeReward(prev);
      segmentRewardSum += r;

      // Collect per micro-step for policy gradient (the action is repeated for the hold duration)
      // This lets the base policy learn "thrust here is good", and the repeated application teaches the value of length.
      states.push(state);
      actions.push(activeAction);
      rewards.push(r);
      totalR += r;

      prev = sim.getInfo();
      holdRemaining--;

      if (sim.landed || sim.crashed) {
        if (inSegment && currentDurIdx >= 0) {
          durSegmentRewards[currentDurIdx] = segmentRewardSum;
        }
        break;
      }

      // Yield periodically to keep the browser responsive.
      // For training data collection we yield far less often (the outer train loop
      // already yields after each episode + after each optimize batch).
      // The old 32-step yield was the single biggest source of wall-time overhead.
      const yieldEvery = forTraining ? 300 : 48;
      if (t > 0 && t % yieldEvery === 0) {
        await new Promise(resolve => setTimeout(resolve, 0));
      }
    }

    // Close any open segment
    if (inSegment && currentDurIdx >= 0) {
      durSegmentRewards[currentDurIdx] = segmentRewardSum;
    }

    return {
      states,
      actions,
      rewards,
      totalReward: totalR,
      success: !!sim.landed,
      steps: sim.frame,
      final: sim.getInfo(),
      // Extra data for training the duration head (thruster length)
      durStates,
      durChosen,
      durSegmentRewards,
    };
  }

  _idxToAction(idx) {
    switch (idx) {
      case 1: return { thrust: true };
      case 2: return { left: true };
      case 3: return { right: true };
      case 4: return { thrust: true, left: true };
      case 5: return { thrust: true, right: true };
      default: return {};
    }
  }

  // Compute discounted returns (used for value targets and for the duration head)
  _computeReturns(rewards) {
    const returns = new Array(rewards.length);
    let G = 0;
    for (let t = rewards.length - 1; t >= 0; t--) {
      G = rewards[t] + this.gamma * G;
      returns[t] = G;
    }
    return returns;
  }

  // Generalized Advantage Estimation (GAE).
  // Much lower variance than pure MC (return - V) while still incorporating multi-step information.
  // Used for the policy advantages. values must be same length as rewards (or padded).
  _computeGAE(rewards, values) {
    const advantages = new Array(rewards.length);
    let gae = 0;
    for (let t = rewards.length - 1; t >= 0; t--) {
      const v = values[t] || 0;
      const nextV = (t + 1 < values.length) ? (values[t + 1] || 0) : 0;
      const delta = rewards[t] + this.gamma * nextV - v;
      gae = delta + this.gamma * this.gaeLambda * gae;
      advantages[t] = gae;
    }
    return advantages;
  }

  // Train for N episodes using Actor-Critic (policy gradient + value baseline) + entropy + curriculum.
  // Now also trains a duration head so the model can learn to hold thrusters longer (e.g. sustained main thrust
  // to slow descent instead of short pulses that let the lander fall too fast).
  //
  // Next big speedup opportunity: vectorized / parallel environment rollouts.
  // Instead of 1 LanderPhysics + 1 predict per decision, run 8-32 independent sims in lockstep,
  // gather the states that need a fresh decision, do a single batched predict([N,8]), then
  // dispatch actions + advance only the sims that need it. With the duration/hold mechanic this
  // requires a small "which envs are ready for a decision" mask, but it is very doable and
  // typically gives near-linear scaling on collection (the current dominant cost).
  async train({ episodes = 200, batchSize = 28, onProgress = null } = {}) {
    if (!this.model) await this.init();

    // Ensure we're on the fast CPU backend for the collection + update loop.
    // (init() already forces it, but this guards re-entrancy or external backend switches.)
    if (tf.getBackend() !== 'cpu') {
      await tf.setBackend('cpu');
      await tf.ready();
    }

    let totalReward = 0;
    let successes = 0;
    let bestReward = -Infinity;
    let collected = 0;

    const allStates = [];
    const allActions = [];
    const allAdvantages = [];
    const allValueTargets = []; // Monte Carlo returns for critic training

    // Data for the duration ("thruster length") head
    const allDurStates = [];
    const allDurChosen = [];
    const allDurAdvantages = [];

    for (let ep = 0; ep < episodes; ep++) {
      // Curriculum: start easy (low difficulty), ramp to full difficulty
      const progress = (ep + 1) / episodes;
      const difficulty = Math.min(1.0, progress * 1.15);

      const traj = await this.runEpisode(900, null, true, difficulty);
      totalReward += traj.totalReward;
      if (traj.success) successes++;
      if (traj.totalReward > bestReward) bestReward = traj.totalReward;

      // --- Policy / value data (micro steps, with repeated actions during holds) ---
      const returns = this._computeReturns(traj.rewards);

      let values = new Array(traj.states.length).fill(0);
      if (traj.states.length > 0) {
        const sTensor = tf.tensor2d(traj.states, [traj.states.length, 8]);
        const [, , vTensor] = this.model.predict(sTensor); // note: now 3 outputs, value is last
        values = Array.from(vTensor.dataSync());
        vTensor.dispose();
        sTensor.dispose();
      }

      // Use GAE for advantages (lower variance, better learning signal than raw MC returns - V).
      // Value targets still use the full Monte-Carlo returns (good for the critic).
      const advantages = this._computeGAE(traj.rewards, values);

      const advMean = advantages.reduce((a, b) => a + b, 0) / advantages.length;
      let advStd = Math.sqrt(advantages.reduce((a, b) => a + (b - advMean) ** 2, 0) / advantages.length) || 1;
      if (!isFinite(advStd) || advStd < 1e-6) advStd = 1;

      for (let i = 0; i < traj.states.length; i++) {
        allStates.push(traj.states[i]);
        allActions.push(traj.actions[i]);
        allAdvantages.push((advantages[i] - advMean) / advStd);
        allValueTargets.push(returns[i]);
      }
      collected += traj.states.length;

      // --- Duration head data ---
      // durSegmentRewards are the summed rewards over each hold. We treat them as the 'reward' for the duration choice.
      if (traj.durStates && traj.durStates.length > 0) {
        const durReturns = this._computeReturns(traj.durSegmentRewards); // discount the segment returns

        const durMean = durReturns.reduce((a, b) => a + b, 0) / durReturns.length;
        let durStd = Math.sqrt(durReturns.reduce((a, b) => a + (b - durMean) ** 2, 0) / durReturns.length) || 1;
        if (!isFinite(durStd) || durStd < 1e-6) durStd = 1;

        for (let i = 0; i < traj.durStates.length; i++) {
          allDurStates.push(traj.durStates[i]);
          allDurChosen.push(traj.durChosen[i]);
          allDurAdvantages.push((durReturns[i] - durMean) / durStd);
        }
      }

      if (onProgress) {
        onProgress({
          episode: ep + 1,
          episodes,
          successes,
          avgReward: totalReward / (ep + 1),
          bestReward,
          collected,
        });
      }

      await new Promise(resolve => setTimeout(resolve, 0));

      if (allStates.length >= batchSize * 3.2 || ep === episodes - 1) {
        // Global norm for main policy advantages
        const gMean = allAdvantages.reduce((a, b) => a + b, 0) / allAdvantages.length;
        let gStd = Math.sqrt(allAdvantages.reduce((a, b) => a + (b - gMean) ** 2, 0) / allAdvantages.length) || 1;
        if (!isFinite(gStd) || gStd < 1e-6) gStd = 1;
        const normedAdv = allAdvantages.map(a => (a - gMean) / gStd);

        // Also norm duration advantages if we have any
        let normedDurAdv = allDurAdvantages;
        if (allDurAdvantages.length > 0) {
          const dMean = allDurAdvantages.reduce((a, b) => a + b, 0) / allDurAdvantages.length;
          let dStd = Math.sqrt(allDurAdvantages.reduce((a, b) => a + (b - dMean) ** 2, 0) / allDurAdvantages.length) || 1;
          if (!isFinite(dStd) || dStd < 1e-6) dStd = 1;
          normedDurAdv = allDurAdvantages.map(a => (a - dMean) / dStd);
        }

        await this._optimizeBatch(allStates, allActions, normedAdv, allValueTargets, allDurStates, allDurChosen, normedDurAdv);
        allStates.length = 0;
        allActions.length = 0;
        allAdvantages.length = 0;
        allValueTargets.length = 0;
        allDurStates.length = 0;
        allDurChosen.length = 0;
        allDurAdvantages.length = 0;

        await new Promise(resolve => setTimeout(resolve, 0));
      }
    }

    const avgR = totalReward / episodes;
    const successRate = successes / episodes;

    return {
      episodes,
      avgReward: avgR,
      bestReward,
      successes,
      successRate,
      collectedSteps: collected,
    };
  }

  async _optimizeBatch(states, actions, advantages, valueTargets, durStates = [], durChosen = [], durAdvantages = []) {
    if (!states.length) return;

    const xs = tf.tensor2d(states, [states.length, 8]);
    const oneHot = tf.oneHot(tf.tensor1d(actions, 'int32'), this.actionSize);
    const advTensor = tf.tensor1d(advantages);
    const valTargets = tf.tensor1d(valueTargets);

    // Duration data (optional) — note: dur batch size is typically smaller
    // (macro decisions vs repeated micro-steps).
    let durXs = null;
    let durOneHot = null;
    let durAdvTensor = null;
    const hasDur = durStates.length > 0 && durChosen.length > 0 && durAdvantages.length > 0;

    if (hasDur) {
      durXs = tf.tensor2d(durStates, [durStates.length, 8]);
      durOneHot = tf.oneHot(tf.tensor1d(durChosen, 'int32'), this.numDurations);
      durAdvTensor = tf.tensor1d(durAdvantages);
    }

    // Unified loss: policy+value (+ optional duration) in a *single* computeGradients + applyGradients.
    // This undoes the prior split into two separate optimizer steps (which could lead to
    // Adam internal state + grad map having crossed head shapes like [hidden,6] vs [hidden,1]
    // during assign because of sequential partial updates on shared vars + full-model forwards).
    // We use *selective* layer application so each path only ever executes the heads it needs:
    //   - main path: never runs durationLayer
    //   - dur path: never runs policyLayer or valueLayer
    // Therefore the tape for this loss only sees correctly-shaped vars, grads always match
    // var shapes (e.g. value/kernel is always [hidden,1], never fed a [hidden,6] grad tensor),
    // and shared backbone receives the proper summed gradient from both terms before the
    // single applyGradients.
    const lossFn = () => {
      return tf.tidy(() => {
        // Main path (micro-steps batch): policy + value only. Duration head not touched.
        const h1 = this.h1Layer.apply(xs);
        const h2 = this.h2Layer.apply(h1);
        const logits = this.policyLayer.apply(h2);
        const valuePred = this.valueLayer.apply(h2);

        const logProbs = tf.logSoftmax(logits, 1);
        const probs = tf.softmax(logits, 1);

        const policyTerm = tf.sum(
          tf.mul(tf.mul(logProbs, oneHot), tf.expandDims(advTensor, 1))
        );

        const entropyPerSample = tf.neg(tf.sum(tf.mul(probs, logProbs), 1));
        const entropy = tf.sum(entropyPerSample);

        const valuePredFlat = valuePred.squeeze();
        const valueLoss = tf.mean(tf.squaredDifference(valuePredFlat, valTargets));

        const policyObjective = tf.add(policyTerm, tf.mul(this.entropyCoef, entropy));
        let totalLoss = tf.add(tf.neg(policyObjective), tf.mul(this.valueCoef, valueLoss));

        if (hasDur) {
          // Separate forward for duration data (different batch of states + different size).
          // Only the duration head + shared; policy/value heads not executed for this sub-path.
          const dh1 = this.h1Layer.apply(durXs);
          const dh2 = this.h2Layer.apply(dh1);
          const durLogits = this.durationLayer.apply(dh2);

          const durLogProbs = tf.logSoftmax(durLogits, 1);
          const durTerm = tf.sum(
            tf.mul(tf.mul(durLogProbs, durOneHot), tf.expandDims(durAdvTensor, 1))
          );
          // Maximize expected durTerm (policy-gradient style) => negative contribution to loss
          totalLoss = tf.add(totalLoss, tf.neg(durTerm));
        }

        return totalLoss;
      });
    };

    const grads = this.optimizer.computeGradients(lossFn);
    this.optimizer.applyGradients(grads.grads);

    // Single apply for the joint loss (correct moments for shared weights).
    Object.values(grads.grads).forEach(t => t.dispose());
    if (grads.value) grads.value.dispose();

    xs.dispose();
    oneHot.dispose();
    advTensor.dispose();
    valTargets.dispose();

    if (hasDur) {
      durXs.dispose();
      durOneHot.dispose();
      durAdvTensor.dispose();
    }
  }

  // Convenience: synchronous one-step inference used by live game
  // (already implemented via getAction)
}

export default LanderAI;
