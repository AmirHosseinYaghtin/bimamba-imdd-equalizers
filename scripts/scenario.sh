# Sourced by paper_run.sh and paper_baselines.sh: sets XS, the simulator and data overrides of
# one scenario of the paper.
S=data.sim.set
EML="$S.modulator.kind=eml $S.modulator.er_db=5 $S.tx.level_predistort=true"
case "$1" in
  main)   XS="" ;;
  400g)   XS="data.sim.preset=fr4_400g data.rop_train=[-9,3] data.rop_val=[-5,-3,-1] eval.rops=[-9,-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6]" ;;
  eml)    XS="$EML $S.modulator.chirp=0" ;;
  eml-a1) XS="$EML $S.modulator.chirp=1 data.rop_train=[-10,-1] data.rop_val=[-7,-5,-3] eval.rops=[-12,-11,-10,-9,-8,-7,-6,-5,-4,-3,-2,-1,0,1,2]" ;;
  xo20)   XS="$S.xtalk.optical_db=-20" ;;
  xo12)   XS="$S.xtalk.optical_db=-12" ;;
  xe25)   XS="$S.xtalk.tx_electrical_db=-25 $S.xtalk.rx_electrical_db=-25" ;;
  xe17)   XS="$S.xtalk.tx_electrical_db=-17 $S.xtalk.rx_electrical_db=-17" ;;
  *) echo "unknown scenario: $1 (main | eml | eml-a1 | 400g | xo20 | xo12 | xe25 | xe17)" >&2; exit 1 ;;
esac
