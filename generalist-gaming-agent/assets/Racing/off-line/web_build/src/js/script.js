/* eslint no-undef: 0 */

var gameScene
var startScene
var player
var playerHit
var obstacles
var potions
var line
var wobble
var scoreText
var highScore
var startScoreText
var startHighScoreText

const w = 512
const obstacleDamage = 1
const lineDamage = 0.2
const potionHealth = 8
var speed = 4
var score = 0

// The course: every orange and blue square's size, position and arrival.
// It has its own generator (mulberry32), reseeded with a constant by layCourse()
// at the start of every attempt and drawn from only when a square is placed.
// Squares move a whole number of pixels per game tick (Ga's fixed 60 Hz update),
// so where they are depends only on the tick count since the attempt began:
// not on input timing, the frame rate, earlier attempts, or the particles and
// sounds that still use Math.random.
const courseSeed = 20260927
var courseState = courseSeed

function courseInt(min, max) {
  courseState = (courseState + 0x6D2B79F5) >>> 0
  var v = Math.imul(courseState ^ (courseState >>> 15), courseState | 1)
  v ^= v + Math.imul(v ^ (v >>> 7), v | 61)
  return Math.floor(((v ^ (v >>> 14)) >>> 0) / 4294967296 * (max - min + 1)) + min
}

var g = ga(w, w, setup)
g.start()

function setup() {
  // Create different scenes
  startScene = g.group()
  gameScene = g.group()
  gameScene.visible = false

  // Check for highscore
  highScore = localStorage.getItem("highScore")
  if (!highScore) highScore = 0

  // Create Start scene
  var title = g.text("OFF LINE", "bold 96px Arial", "dodgerblue", 20, 20)
  g.canvas.ctx.font = title.font
  title.width = g.canvas.ctx.measureText(title.content).width
  title.x = (w - title.width) / 2
  startScene.addChild(title)

  var helpText = g.text("press space to start", "bold 32px Arial", "dodgerblue", 20, 20)
  g.canvas.ctx.font = helpText.font
  helpText.width = g.canvas.ctx.measureText(helpText.content).width
  helpText.x = (w - helpText.width) / 2
  helpText.y = 112 + 16
  startScene.addChild(helpText)

  startScoreText = g.text("Score: 0", "32px Arial", "dodgerblue", 20, 20)
  g.canvas.ctx.font = startScoreText.font
  startScoreText.width = g.canvas.ctx.measureText(startScoreText.content).width
  startScoreText.x = (w - startScoreText.width) / 2
  startScoreText.y = 128 + 16 + 32
  startScene.addChild(startScoreText)

  startHighScoreText = g.text("Highscore: " + highScore, "32px Arial", "dodgerblue", 20, 20)
  g.canvas.ctx.font = startHighScoreText.font
  startHighScoreText.width = g.canvas.ctx.measureText(startHighScoreText.content).width
  startHighScoreText.x = (w - startHighScoreText.width) / 2
  startHighScoreText.y = 128 + 16 + 32 + 32
  startScene.addChild(startHighScoreText)

  startScene.addChild(g.text("Move around with Arrow Keys", "16px Arial Black, Arial", "slateblue", 20, 384 - 32))
  startScene.addChild(g.text("Your score is the amount of time you spend on the line", "16px Arial Black, Arial", "slateblue", 20, 384))
  startScene.addChild(g.text("Stay on the green line or else your health will drain", "16px Arial Black, Arial", "green", 20, 384 + 32))
  startScene.addChild(g.text("Avoid the orange squares or else your health will drain very quickly", "16px Arial", "orangered", 20, 384 + 96))
  startScene.addChild(g.text("Pick up the blue squares to increase your health", "16px Arial Black, Arial", "dodgerblue", 20, 384 + 64))

  g.backgroundColor = 'navajowhite'

  // Create line
  line = g.rectangle(5, g.canvas.height, 'yellowgreen')
  line.x = w / 2 - 5 / 2
  line.y = 0
  gameScene.addChild(line)

  // Create obstacles and potions; layCourse() sizes and places them
  obstacles = []
  for (let i = 0; i < 5; i++) {
    var o = g.rectangle(32, 32, 'orange')
    gameScene.addChild(o)
    obstacles.push(o)
  }

  potions = []
  for (let i = 0; i < 2; i++) {
    var p = g.rectangle(16, 16, 'dodgerblue')
    gameScene.addChild(p)
    potions.push(p)
  }

  layCourse()

  // Create the player
  var outerBar = g.rectangle(32, 32, 'black')
  var innerBar = g.rectangle(32, 32, 'dodgerblue')
  // Group the inner and outer bars
  player = g.group(outerBar, innerBar)
  // Set the "innerBar" as a property of the player
  player.outer = outerBar
  player.inner = innerBar
  player.x = g.canvas.width / 2 - player.width / 2
  player.y = g.canvas.height - 2 * player.height
  g.fourKeyController(player, speed, 38, 39, 40, 37)
  gameScene.addChild(player)

  // Create score text
  scoreText = g.text("0", "bolder 32px Arial", "dodgerblue", 20, 20)
  gameScene.addChild(scoreText)

  // Start the game when space is pressed; every attempt starts in reset()
  g.key.space.press = function () {
    g.state = reset
    g.key.space.press = undefined
  }
}

// The opening wave, as setup() first drew it: obstacles near the line, potions wider
function layCourse() {
  courseState = courseSeed

  obstacles.forEach((o) => {
    o.width = courseInt(16, 32)
    o.height = courseInt(16, 32)
    o.y = courseInt(-o.halfHeight * 20, -o.halfHeight)
    o.x = courseInt(w / 2.5, w - w / 2.5)
    o.vy = speed
  })

  potions.forEach((p) => {
    p.y = courseInt(-p.halfHeight * 20, -p.halfHeight)
    p.x = courseInt(w / 4, w - w / 4)
    p.vy = speed
    p.visible = true
  })
}

function play() {
  // Speed up the game gradually
  speed = speed * 1.0001

  g.move(player)
  g.contain(player, g.stage.localBounds)

  // Update obstacles
  obstacles.forEach((o) => {
    // Move to the top again if at the bottom
    if (o.y > g.canvas.height + o.height) {
      o.x = courseInt(w / 4, w - w / 4)
      o.y = courseInt(-o.halfHeight * 20, -o.halfHeight)
    }

    g.move(o)

    // Check for collision between obstacle and player
    if (g.hitTestRectangle(player, o)) {
      playerHit = true
    }

    // Speed up
    o.vy = speed
  })

  // Update potions
  potions.forEach((p) => {
    var w = g.canvas.width

    // Move to the top again if at the bottom, collected or not
    if (p.y > g.canvas.height + p.height) {
      p.x = courseInt(w / 4, w - w / 4)
      p.y = courseInt(-p.halfHeight * 20, -p.halfHeight)
      p.visible = true
    }

    g.move(p)

    // Check for collision between potion and player
    if (p.visible && g.hitTestRectangle(player, p)) {
      if (wobble) {
        g.tweens = []
        wobble.tweens = []
        player.scaleX = 1
        player.scaleY = 1
      }
      wobble = g.wobble(player, 1.2, 1.2, 10, 10, 10, -10, -10, 0.9, true)

      // Create particles
      particles(p, 'dodgerblue', 20)
      playBubbles()
      // Update healthbar
      if (player.inner.height + potionHealth <= 32) {
        player.inner.y -= potionHealth
        player.inner.height += potionHealth
      } else {
        player.inner.y = 0
        player.inner.height = 32
      }
      // Collected: it falls on unseen and returns when it reaches the bottom
      p.visible = false
    }

    // Speed up
    p.vy = speed
  })

  if (playerHit) {
    player.inner.fillStyle = 'slateblue'
    player.inner.y += obstacleDamage
    player.inner.height -= obstacleDamage
    particles(player, 'orange', 5)
  } else {
    player.inner.fillStyle = 'dodgerblue'
  }

  playerHit = false

  // Check for collision with line
  if (!g.hitTestRectangle(player, line)) {
    player.inner.y += lineDamage
    player.inner.height -= lineDamage
    player.inner.fillStyle = 'slateblue'
    line.fillStyle = 'slateblue'
  } else {
    line.fillStyle = 'yellowgreen'
    score++
    scoreText.content = Math.floor(score / 10)
  }

  if (player.inner.height <= 0) {
    player.outer.fillStyle = 'tomato'
    particles(player, 'tomato', 20)

    // Check if highscore
    if (Math.floor(score / 10) > Number(highScore)) {
      highScore = Math.floor(score / 10)
      localStorage.setItem("highScore", highScore)
    }

    g.state = end
  }
}

function end() {
  gameScene.visible = false

  startScoreText.content = "Score: " + Math.floor(score / 10)
  startHighScoreText.content = "Highscore: " + highScore
  startScene.visible = true

  // Start again when space is pressed
  g.key.space.press = function () {
    g.state = reset
    g.key.space.press = undefined
  }
}

function reset() {
  score = 0
  speed = 4

  // The same course every attempt
  layCourse()

  player.x = g.canvas.width / 2 - player.width / 2
  player.y = g.canvas.height - 2 * player.height
  player.inner.y = 0
  player.inner.height = 32
  player.outer.fillStyle = "black"
  player.inner.fillStyle = "dodgerblue"

  startScene.visible = false
  gameScene.visible = true

  g.state = play

}

function particles(element, color, amount) {
  g.particleEffect(
    element.x + 16, // The particle’s starting x position
    element.y + 16, // The particle’s starting y position
    function () { // Particle function
      return g.rectangle(8, 8, color)
    },
    amount, // Number of particles
    0.1, // Gravity
    true, // Random spacing
    0, 6.28, // Min/max angle
    4, 8, // Min/max size
    1, 2, // Min/max speed
    0.005, 0.01, // Min/max scale speed
    0.005, 0.01, // Min/max alpha speed
    0.05, 0.1 // Min/max rotation speed
  )
}

function playBubbles() {
  g.soundEffect(0, 0.05, 0.05, 'sine', 1, 0, 0, 1000, true, 1000)
  g.soundEffect(250, 0.05, 0.05, 'sine', 1, 0, 0.05, 1000, true, 1000)
  g.soundEffect(500, 0.05, 0.05, 'sine', 1, 0, 0.1, 1000, true, 500)
}
