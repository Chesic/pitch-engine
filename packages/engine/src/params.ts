/**
 * Model parameters. Physics values follow the published pitch control model
 * (Spearman, "Beyond Expected Goals", MIT Sloan 2018) as popularized in the
 * Friends-of-Tracking open implementations. They need no training data.
 */
export interface EngineParams {
  /** Player top running speed, m/s. */
  maxPlayerSpeed: number;
  /** Seconds before a player reacts and changes direction. */
  reactionTime: number;
  /** Spread of the arrival-time uncertainty, seconds. */
  ttiSigma: number;
  /** Ball-control rate for attackers, 1/s. */
  lambdaAtt: number;
  /** Multiplier giving defenders an edge in contesting the ball. */
  kappaDef: number;
  /** Multiplier for goalkeepers (they can use their hands). */
  kappaGK: number;
  /** Average pass speed, m/s. */
  avgBallSpeed: number;
  /** Average dribbling speed, m/s. */
  carrySpeed: number;
  integrationDt: number;
  maxIntegrationTime: number;
  convergenceTol: number;
  /** Players who can reach the ball within this many seconds are "active". */
  activeTimeThreshold: number;
  /** Teammates of the ball carrier within this distance are pass targets. */
  maxPassDistance: number;
  /** Shots are only considered inside this distance from goal. */
  maxShotDistance: number;
  /** Momentum smoothing window, seconds. */
  momentumWindow: number;
  /** With no ball owner given, the nearest player within this distance (m) has the ball. */
  carrierRadius: number;
}

export const DEFAULT_PARAMS: EngineParams = {
  maxPlayerSpeed: 5,
  reactionTime: 0.7,
  ttiSigma: 0.45,
  lambdaAtt: 4.3,
  kappaDef: 1.72,
  kappaGK: 3.0,
  avgBallSpeed: 15,
  carrySpeed: 4,
  integrationDt: 0.04,
  maxIntegrationTime: 10,
  convergenceTol: 0.01,
  activeTimeThreshold: 4,
  maxPassDistance: 40,
  maxShotDistance: 35,
  momentumWindow: 10,
  carrierRadius: 3,
};

export const withParams = (p?: Partial<EngineParams>): EngineParams => ({
  ...DEFAULT_PARAMS,
  ...p,
});
