# dopamine rpe model

small project where I build a temporal difference (TD) learning agent and check whether its reward prediction error signal lines up with how dopamine neurons actually fire during classical conditioning.

the classic result is from Schultz's monkey recordings: early in training, dopamine neurons burst right when reward lands. once the animal learns a cue predicts the reward, the burst shifts back to the cue instead. if you then withhold the reward the animal was expecting, firing dips below baseline at the moment reward should have happened. TD learning's RPE term produces the exact same pattern for free, which is the whole reason people got excited about connecting RL theory to dopamine in the first place.

## what's actually in here

- `src/environment.py`: a bare-bones conditioning task, a cue shows up and reward follows a few steps later, one trial at a time
- `src/td_agent.py`: TD(0) agent that keeps a value estimate per time step and updates it off the RPE
- `src/simulate.py`: runs a batch of trials, including one trial partway through where the reward gets skipped
- `src/plotting.py`: makes the two plots below

## results

RPE burst starts locked to reward, then migrates to the cue as the value function learns to predict it:

![rpe shift](results/rpe_shift.png)

and when reward is withheld on a trial where it's expected, the RPE goes negative instead of just sitting at zero:

![omission dip](results/omission_dip.png)

## running it

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python3 src/plotting.py
```

plots land in `results/`.

## why this is interesting

this isn't a new finding, it's a 90s idea (Montague, Dayan, Schultz) that still holds up. what I like about rebuilding it myself is that you don't need real electrode recordings to see the pattern show up, a plain TD learner reproduces the shape of the signal almost exactly. it's a nice small example of theory in computational neuroscience actually predicting biology instead of just describing it after the fact.

next thing I want to try is swapping the flat value table for a linear function approximator over a stretched time representation, closer to how the actual TD model literature handles this instead of a lookup table per timestep.
