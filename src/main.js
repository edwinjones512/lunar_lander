import Phaser from 'phaser';
import GameScene from './scenes/GameScene.js';

const config = {
  type: Phaser.AUTO,
  width: 800,
  height: 600,
  parent: 'game-container',
  backgroundColor: '#0a0a12',
  physics: {
    default: 'arcade',
    arcade: { debug: false }
  },
  scene: [GameScene],
};

const game = new Phaser.Game(config);

// Expose a small API so the HTML UI can control AI mode / inject controller
window.__LUNAR_GAME__ = {
  setAIController(controller) {
    const scene = game.scene.getScene('GameScene');
    if (scene) scene.setAIController(controller);
  },
  setMode(mode) {
    const scene = game.scene.getScene('GameScene');
    if (scene) scene.setMode(mode);
  },
  restart() {
    const scene = game.scene.getScene('GameScene');
    if (scene) scene.restart();
  },
  getScene() {
    return game.scene.getScene('GameScene');
  }
};

export default game;
