from argparse import ArgumentParser
from .signaling_game import SignalingGame

def get_args():
  parser = ArgumentParser()
  parser.add_argument("num_states", type=int, help="number of states")
  parser.add_argument("num_signals", type=int, help="number of signals")
  parser.add_argument("num_actions", type=int, help="number of actions")
  parser.add_argument("reward_param_1", type=float, 
                      help="first parameter for reward function")
  parser.add_argument("reward_param_2", type=float, 
                      help="second parameter for reward function")
  parser.add_argument("-n", "--null", help="null signal", action="store_true")
  parser.add_argument("num_iter", type=int, 
                      help="number of iterations for simulation")
  parser.add_argument("-r", "--record", type=int, default=-1, help="record interval")

  args = parser.parse_args()

  return (args.num_states, args.num_signals, args.num_actions, 
          args.reward_param_1, args.reward_param_2, args.null,
          args.num_iter, args.record)

def main(info=None):
  if info == None:
    (nstates, nsignals, nactions, rp1, rp2, null, niter, record) = get_args()
  else:
    (nstates, nsignals, nactions, rp1, rp2, null, niter, record, repeat_num, gif_choice, distrobution, start_seed) = info

  # Initialize the game
  game = SignalingGame(nstates, nsignals, nactions, 
                       (rp1, rp2), null_signal=null, dist=distrobution)

  # set the random seeds
  game.set_random_seed(start_seed)

  # run the main game loop
  game(niter, record, repeat_num=repeat_num, make_gif=gif_choice)

if __name__ == '__main__':
  main()