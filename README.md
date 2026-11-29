# slot_attention

The slot-attention capability of the Silver numerical stack. It owns the
grouping of a set of inputs into **slots** - a fixed number of vectors that
each describe one part of the set - and the decoding of those slots back into
a reconstruction.

Everything here is plain Silver. The bundle depends on three others: the
dense numeric core for the matrix, the softmax and the seeded random source;
the perceptron bundle for the affine transform, the normalization and the
nonlinearity; and the recurrent-network bundle for the gated recurrent cell
that refines the slots. It owns the grouping itself and nothing that belongs
to one of those three.

## Ownership and layering

- **Layer:** neural-network library (layer 4 of the architecture in
  `artificial/NOTE.md`). The bundle owns the grouping *operation*; the
  encoder, the decoder and the training loop that use it live elsewhere.
- **Depends on:** the dense numeric core (`ndarray.qs`), the perceptron
  bundle (`mlp.qs`) and the recurrent-network bundle (`rnn.qs`).
- **Owns:** the competition between slots over the inputs, the shares and the
  weights that competition produces, the refinement of the slots, the
  initialization that draws the first slots, the grouping with several
  heads, the decoding of the slots over a grid, and the decision to keep a
  slot.
- **Must not duplicate:** the normalization, the affine transform, the
  nonlinearity and the gated recurrent cell. They belong to the perceptron
  bundle and to the recurrent-network bundle, and this bundle imports them.
- **Must not contain:** the assignment of slots to targets, the transport
  between two sets of slots, the reconstruction losses, the metrics, or a
  training loop. The assignment belongs to the slot-matching bundle, the
  losses and the metrics to the shared learning components, and the training
  loop to the workflows.
- **Does not depend on:** a network family and a workflow. The bundle sits
  below the applications that use it.

## Modules

| Module | Source file | Responsibility |
| --- | --- | --- |
| `slot_initialization` | `src/slot_initialization.sr` | The parameters that draw the first slots: a mean and the logarithm of a width. |
| `slot_competition` | `src/slot_competition.sr` | The competition itself: the overlaps, the shares over the competitors, the weights over the positions, and the weighted means. |
| `slot_refinement` | `src/slot_refinement.sr` | The refinement of a slot: the gated recurrent update and the correction that follows it. |
| `slot_attention` | `src/slot_attention.sr` | The grouping of a set of inputs into slots, and the answer it gives. |
| `multi_head_slot_attention` | `src/multi_head_slot_attention.sr` | The grouping with the competition running in several heads. |
| `slot_decoding` | `src/slot_decoding.sr` | The slots spread over a grid, the masks shared out over the slots, and the mixture of the reconstructions. |
| `adaptive_slot_selection` | `src/adaptive_slot_selection.sr` | The decision to keep a slot, read from the slot itself. |

## The grouping in one paragraph

The grouping takes a set of inputs - one vector per position - and answers a
set of slots, one vector per slot. It runs in rounds, and every round puts
the slots against the inputs again and refines them by what they won. The
rounds are what separate the slots from each other; the first round only
breaks the tie between slots that started alike.

One round holds three steps. The slots are normalized and turned into
queries, and the inputs are turned into keys and values. Every position then
compares itself with every slot, and the comparisons become the shares of
the slots over the positions. The weighted mean of the values is the update
of every slot, and the update refines the slot through a gated recurrent
cell and a small correction.

## The competition in one paragraph

The competition is two normalizations, and the order matters.

The first one is taken **over the slots**: for one position, the overlaps of
the slots become shares that add up to one. This is the step that makes the
slots compete - a position that one slot matches well is taken away from the
others.

The second one is taken **over the positions**: the shares of one slot are
spread over the positions, so every slot holds a distribution of its own.
A small number is added to every share before the total is taken, so a slot
that no position prefers still holds a share instead of nothing, and a
position that a slot did not win still counts for something.

Both answers are worth keeping, and the grouping returns both. The **shares**
say how much a position belongs to each slot, and the shares of one position
add up to one over the slots; they are the mask of the grouping. The
**weights** say how much of each position a slot took, and the weights of one
slot add up to one over the positions; they are what the update of the slot
is built from.

## Choices worth knowing

- **The query is made from the normalized slot, and the cell reads the slot
  as it was before the normalization.** The query therefore compares like
  with like, while the recurrent cell sees the slot the previous round left
  behind rather than the normalized copy of it.
- **The correction is added after the cell, and it runs in every round.** The
  correction is a small perceptron over the normalized answer of the cell.
- **The small number is added after the shares are taken.** The shares are
  therefore the plain competition between the slots, and the small number
  only decides how a position that nobody won is shared out.
- **The factor the overlaps are scaled by follows the width the overlap was
  taken over.** It is the width of a slot in the plain grouping and the width
  of one head in the grouping with several heads.
- **The heads may compete separately or together.** In the separate form
  every head competes on its own and the heads do not see each other. In the
  joint form the heads and the slots compete together, so a head that
  matches a position well takes it from the other heads as well. Both forms
  are available; the separate one is the default.
- **One mean and one width serve every slot.** The first slots are a draw
  around a shared mean, so the slots start alike and the grouping is the
  only thing that tells them apart.
- **The grouping and the decoding are separate.** A decoder receives the
  slots and nothing else; it never sees the weights of the competition. A
  caller that wants the mask of the grouping reads the shares.

## Public API

### `slot_initialization`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `SlotInitialization` | `class` | The mean and the logarithm of the width that draw the first slots. |
| `SlotInitialization` | `construct(int size, float64 meanValue = 0.0, float64 logDeviationValue = 0.0)` | The parameters for a slot of the given width. The width is held as its logarithm, so a learned number may be negative while the width stays positive. |
| `size` | `int size()` | The number of components of a slot. |
| `meanValues` | `float64[] meanValues()` | The mean of the draw. |
| `logDeviationValues` | `float64[] logDeviationValues()` | The logarithm of the width of the draw. |
| `deviationValues` | `float64[] deviationValues()` | The width of the draw: the exponential of the learned logarithm. |
| `setMean` | `void setMean(float64[] values)` | The mean of the draw, one entry per component. |
| `setLogDeviation` | `void setLogDeviation(float64[] values)` | The logarithm of the width of the draw, one entry per component. |
| `draw` | `float64[][] draw(int slotCount, RandomSource random)` | The first slots: the mean plus the width times a normal draw. |

### `slot_competition`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `slotScores` | `float64[][] slotScores(float64[][] keys, float64[][] queries, float64 scale)` | The overlap of every key with every query, scaled. The result holds one row per position and one column per slot. |
| `competitionShares` | `float64[][] competitionShares(float64[][] overlaps)` | The share of every competitor at every position. The shares of one position add up to one. This is the share before the small number is added. |
| `competitionWeights` | `float64[][] competitionWeights(float64[][] shares, float64 epsilon)` | The weight of every competitor over the positions. A small number is added to every share before the total is taken. The weights of one competitor add up to one. |
| `slotCompetitionWeights` | `float64[][] slotCompetitionWeights(float64[][] scores, float64 epsilon)` | The two normalizations in one call. |
| `slotWeightedMeans` | `float64[][] slotWeightedMeans(float64[][] values, float64[][] weights)` | The weighted mean of the values over the positions, one mean per slot. |
| `slotSharesAt` | `float64[] slotSharesAt(float64[][] weights, int position)` | The share of every slot at one position, normalized over the slots. |

### `slot_refinement`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `refineSlots` | `float64[][] refineSlots(float64[][] previousSlots, float64[][] updates, RecurrentLayer updateCell, LayerNormalization updateNormalization, PerceptronLayer[] residualLayers)` | One round of the refinement: the gated recurrent cell first, the correction after it. |

### `slot_attention`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `SlotAttention` | `class` | The grouping of a set of inputs into slots. |
| `SlotAttention` | `construct(int slotCount, int slotSize, int iterationCount, int hiddenSize, float64 epsilon = 1e-8)` | A grouping with the given number of slots, the width of a slot, the number of rounds and the hidden width of the correction. The hidden width is never smaller than the width of a slot. |
| `slotCount` | `int slotCount()` | The number of slots the grouping answers. |
| `slotSize` | `int slotSize()` | The number of components of a slot. |
| `iterationCount` | `int iterationCount()` | The number of rounds the grouping runs. |
| `hiddenSize` | `int hiddenSize()` | The hidden width of the correction. |
| `epsilon` | `float64 epsilon()` | The small number the competition adds to every share. |
| `scale` | `float64 scale()` | The factor the overlaps are scaled by. |
| `initialization` | `SlotInitialization initialization()` | The parameters that draw the first slots. |
| `queryProjection` | `AffineLayer queryProjection()` | The transform that turns the slots into queries. It holds no bias. |
| `keyProjection` | `AffineLayer keyProjection()` | The transform that turns the inputs into keys. It holds no bias. |
| `valueProjection` | `AffineLayer valueProjection()` | The transform that turns the inputs into values. It holds no bias. |
| `inputNormalization` | `LayerNormalization inputNormalization()` | The normalization of the inputs. |
| `slotNormalization` | `LayerNormalization slotNormalization()` | The normalization of the slots, taken before every round. |
| `updateNormalization` | `LayerNormalization updateNormalization()` | The normalization of the slots, taken before the correction. |
| `updateCell` | `RecurrentLayer updateCell()` | The gated recurrent cell that refines the slots. |
| `residualLayers` | `PerceptronLayer[] residualLayers()` | The layers of the correction. |
| `group` | `SlotGrouping group(float64[][] inputs, RandomSource random)` | The grouping of the inputs into slots. |
| `SlotGrouping` | `class` | The answer of a grouping. |
| `SlotGrouping.slots` | `public prop float64[][]` | The slots: one vector per slot. |
| `SlotGrouping.shares` | `public prop float64[][]` | The share of every slot at every position. |
| `SlotGrouping.weights` | `public prop float64[][]` | The weight of every slot over every position. |
| `SlotGrouping.slotCount` | `int slotCount()` | The number of slots. |
| `SlotGrouping.positionCount` | `int positionCount()` | The number of positions the shares and the weights cover. |
| `SlotGrouping.shareAt` | `float64 shareAt(int position, int slot)` | The share of one slot at one position. |
| `SlotGrouping.weightAt` | `float64 weightAt(int position, int slot)` | The weight of one slot over one position. |
| `seededSlotAttention` | `SlotAttention seededSlotAttention(int slotCount, int slotSize, int iterationCount, int hiddenSize, RandomSource random, float64 epsilon = 1e-8)` | A grouping whose parameters are drawn from a random source. |
| `applySeededUpdateCell` | `void applySeededUpdateCell(RecurrentLayer cell, int slotSize, RandomSource random)` | The parameters of the cell that refines the slots, drawn from a random source. The biases stay at zero. |
| `applySeededInitialization` | `void applySeededInitialization(SlotInitialization initialization, int slotSize, RandomSource random)` | The parameters that draw the first slots, drawn from a random source. |

### `multi_head_slot_attention`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `HeadCompetitionKind` | `enum` | The ways the heads can compete: `Separate` and `Joint`. |
| `MultiHeadSlotAttention` | `class` | The grouping with the competition running in several heads. |
| `MultiHeadSlotAttention` | `construct(int slotCount, int slotSize, int headCount, int headSize, int iterationCount, int hiddenSize, float64 epsilon = 1e-8)` | A grouping with the given number of slots, the width of a slot, the number of heads, the width of one head, the number of rounds and the hidden width of the correction. |
| `slotCount`, `slotSize`, `headCount`, `headSize`, `innerSize`, `iterationCount` | `int ...()` | The sizes of the grouping. `innerSize` is the width of the projections, which is the width of every head added up. |
| `epsilon`, `scale` | `float64 ...()` | The small number of the competition and the factor the overlaps are scaled by. The scale follows the width of one head. |
| `competition` | `HeadCompetitionKind competition()` | The way the heads compete with each other. |
| `setCompetition` | `void setCompetition(HeadCompetitionKind kind)` | The way the heads compete with each other. |
| `initialization`, `queryProjection`, `keyProjection`, `valueProjection`, `combineProjection` | | The parameters of the grouping. The projections hold a bias, and the combine projection joins the heads and brings them back to the width of a slot. |
| `inputNormalization`, `slotNormalization`, `updateNormalization` | `LayerNormalization ...()` | The normalizations of the grouping. |
| `updateCell` | `RecurrentLayer updateCell()` | The gated recurrent cell that refines the slots. |
| `residualLayers` | `PerceptronLayer[] residualLayers()` | The layers of the correction. |
| `group` | `SlotGrouping group(float64[][] inputs, RandomSource random)` | The grouping of the inputs into slots. The shares and the weights of the result are the mean of the heads. |
| `seededMultiHeadSlotAttention` | `MultiHeadSlotAttention seededMultiHeadSlotAttention(int slotCount, int slotSize, int headCount, int headSize, int iterationCount, int hiddenSize, RandomSource random, float64 epsilon = 1e-8)` | A grouping whose parameters are drawn from a random source. |

### `slot_decoding`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `SlotGrid` | `class` | The slots spread over a grid of positions. |
| `SlotGrid` | `construct(float64[][] slots, int width, int height)` | A grid of the given size holding the given slots. |
| `SlotGrid.positions` | `public prop float64[][]` | The description of every slot at every position, one vector per position. Every vector holds the components of every slot one after another. |
| `width`, `height`, `positionCount`, `slotCount`, `componentCount` | `int ...()` | The sizes of the grid. |
| `slotAt` | `float64[] slotAt(int position, int slotIndex)` | The description of one slot at one position. |
| `normalizeMasksOverSlots` | `float64[][] normalizeMasksOverSlots(float64[][] masks)` | The masks of the slots, normalized over the slots. The masks of one position add up to one. |
| `combineSlotReconstructions` | `float64[] combineSlotReconstructions(float64[][] reconstructions, float64[][] masks, int componentCount)` | The mixture of the reconstructions of the slots, taken position by position. |

### `adaptive_slot_selection`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `SlotSelection` | `class` | The decision to keep a slot, read from the slot itself. |
| `SlotSelection` | `construct(int slotSize, float64 temperature = 1.0)` | A decision over slots of the given width. |
| `temperature`, `setTemperature` | `float64 ...()` | The temperature that divides the numbers of the decision. |
| `keepProjection` | `AffineLayer keepProjection()` | The transform that reads the decision from the slots. It answers two numbers per slot: the score of dropping it and the score of keeping it. |
| `keepScores` | `float64[][] keepScores(float64[][] slots)` | The two numbers of every slot. |
| `keepProbabilities` | `float64[] keepProbabilities(float64[][] slots)` | The share of keeping for every slot. |
| `sampleKeepFlags` | `float64[] sampleKeepFlags(float64[][] slots, RandomSource random)` | The decision for every slot: one for a slot that is kept and zero for a slot that is dropped. The decision is drawn, so it is not the same every time. |
| `selectSlots` | `float64[][] selectSlots(float64[][] slots, RandomSource random)` | The slots that were kept. |
| `gumbelNoise` | `float64 gumbelNoise(RandomSource random)` | The noise of one draw: the logarithm of the logarithm of a uniform draw, taken with its sign turned around. |
| `seededSlotSelection` | `SlotSelection seededSlotSelection(int slotSize, RandomSource random, float64 temperature = 1.0)` | A decision whose parameters are drawn from a random source. |

## Build and test

The compiler is the bootstrap compiler in `silverc-rs`. The manifests live at
the project root, one per artifact: `slot_attention.srp` builds the bundle
and `slot_attention_checks.srp` builds the check program. A manifest may not
name a path outside its own project root, so every path in it is relative to
this folder.

```powershell
# rebuild the bundles this one depends on, and publish them here
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\ndarray\ndarray.srp"
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\mlp\mlp.srp"
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\rnn\rnn.srp"
Copy-Item "E:\silver\artificial\ndarray\ndarray.qs" "E:\silver\artificial\slot-attention\deps\ndarray.qs" -Force
Copy-Item "E:\silver\artificial\mlp\mlp.qs" "E:\silver\artificial\slot-attention\deps\mlp.qs" -Force
Copy-Item "E:\silver\artificial\rnn\rnn.qs" "E:\silver\artificial\slot-attention\deps\rnn.qs" -Force

# rebuild the bundle
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\slot-attention\slot_attention.srp"

# compile the check program against the bundle
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\slot-attention\slot_attention_checks.srp"

# run the checks
Set-Location "E:\silver\artificial\slot-attention\tests"; & ".\output\slot_attention_checks.exe"
```

Notes on the build:

- **The bundle build is not the validation gate.** Packing a bundle parses
  each module and refuses to write a bundle whose module does not parse, but
  it does not type-check: a library's own standard-library and sibling-bundle
  imports only resolve when a consumer links it. The check project is the
  real gate - it loads the bundle, resolves the module imports, type-checks
  the whole program, and produces the executable.
- **Every bundle and every program must be built by the same engine.** The
  gap record `language gaps/bundle_built_by_another_engine.md` describes what
  happens when they are not.
- **The check program writes nothing**; it only prints. The working directory
  only matters for the executable path.
- The bundle holds seven modules and the check program imports each of them
  by its module name.

## Validation performed

`tests/slot_attention_checks.sr` is the check program for this bundle. It
prints every value it computes and **refuses to finish** when an expectation
is violated: the failing expectation is printed and the program ends with a
non-zero exit code. A run that ends with exit code `0` therefore means every
expectation held.

What it exercises today:

| Area | What is checked |
| --- | --- |
| Competition | The overlap of a key with the slot that matches it and with the one that does not; the factor the overlaps are scaled by; that the shares of one position add up to one and that the larger share belongs to the slot that matches the position; that the small number changes the weight of a position a slot did not win and that without it the position is worth almost nothing; that the weights of one slot add up to one; that the share of every slot at one position adds up to one. |
| Weighted means | The mean of a worked example, worked out from the weights; that a slot that takes everything gets that value and that a slot that takes nothing gets zero. |
| Refinement | That a cell whose weights are all zero keeps half of the slot; that a cell whose update gate is wide open keeps the whole slot; that a cell whose update gate is shut reads the update; that the correction is added after the cell and lands on the expected numbers. |
| Initialization | That the width of the draw is the exponential of its logarithm; that the same seed draws the same slots; that a draw with almost no width sits at the mean. |
| Grouping | That the grouping answers one slot per slot and one position per input; that the slots of a grouping with a cell whose weights are all zero are exactly the expected numbers; that the shares of one position add up to one and the weights of one slot add up to one; that the same seed gives the same grouping; that the scale and the small number of the grouping are the expected ones. |
| Multi-head grouping | That the grouping answers one slot per slot and covers every position; that the shares of one position add up to one over the slots and the weights of one slot add up to one over the positions; that the same seed gives the same grouping; that the heads may compete together as well as separately and that the joint form keeps the two normalizations; that the scale follows the width of one head. |
| Decoding | That the grid holds one position per cell and one description per slot; that the description of a slot at a position is the slot's own vector; that the masks of one position add up to one over the slots; that the mixture of the reconstructions is the expected one and that a position one slot holds alone is answered by that slot. |
| Selection | That the decision holds two numbers per slot; that two equal numbers leave the decision even and that a clear answer is a share of one; that the decision is one or zero and that a clear slot is kept; that the slots that were kept are the slots of the decisions that kept. |
| Size guards | That a grouping without slots is refused; that a grouping without rounds is refused; that a competition without a positive small number is refused; that a key of the wrong width is refused; that an input of the wrong width is refused; that masks of different lengths are refused; that reconstructions and masks of different lengths are refused; that a grid without a width is refused; that a decision without a positive temperature is refused. |

The check program was run under the bootstrap compiler and under the
interpreter, and both runs produced the same numbers on every line; the only
difference between the two outputs is that the interpreter prints a whole
number with a trailing `.0` where the compiler prints it without. The
self-hosted compiler produces the same numbers too, and stops at the group of
size guards, because a `throw` inside a constructor does not reach the
caller's `try`/`catch` on that engine - the gap record
`language gaps/constructor_exception_handling.md` describes it, and the same
bundle pattern is used by the state-space bundle.

Not covered by the check program: the behavior of the grouping on an empty
set of inputs; the numerical accuracy of the grouping beyond the worked
examples; the grouping with more heads than slots; the decision to keep a
slot under a temperature other than one; and the accuracy of the operators
beyond the tolerances the checks use.

## Known limitations

- **The nested tables are read through a local.** A caller that reads a
  number out of a nested table it fetched from a call must bind the table to
  a local first. The compiled engine reads the storage address of the row
  instead of the number when the table is indexed inside the call itself;
  the gap record `language gaps/nested_string_array_index.md` describes the
  defect and its case A. The tables of `SlotGrouping` and of `SlotGrid` are
  published as properties rather than as accessor methods, which is the
  shape that reads correctly everywhere.
- **Only two levels of tables.** A table of tables of tables is not used
  anywhere in the bundle. A read of three levels loses the kind of the
  number in the compiled engine, and the interpreter does not answer it
  either, so the bundle keeps every table two levels deep.
- **A write into a nested table is written directly.** A row of a table is
  copied when it is read, so a write that goes through a bound row does not
  reach the table. The bundle writes `table[row][column] = value` and never
  writes through a row it has bound.
- **One element type.** Every number is a `float64`. There is no
  single-precision, integer, complex or boolean storage and no dtype
  attribute.
- **Two dimensions only.** A set of inputs is a list of vectors and a vector
  is a list of numbers. There is no shape vector, no rank, no views, no
  slices, no broadcasting and no strided access.
- **No batch.** The grouping answers one set of slots for one set of
  inputs. A caller with several sets runs the grouping once per set.
- **No gradients.** The bundle computes values. The differentiation of the
  grouping belongs to the shared gradient bundle, and the bundle holds no
  graph.
- **The cell is the shared one.** The rows of the weights of the recurrent
  cell are ordered reset, update and candidate, and every gate holds one row
  of numbers for every component of a slot. That order belongs to the
  recurrent-network bundle; this bundle only says which rows it uses.
- **The decision to keep a slot is a sample.** The straight-through
  gradient of the decision is not computed here; a caller that trains the
  decision needs the shared gradient bundle.
- **The masks of the decoding are the caller's.** The bundle normalizes the
  masks over the slots and mixes the reconstructions with them, but it does
  not produce them. A decoder that produces its own masks is the ordinary
  case; a caller that wants the mask of the grouping reads the shares of the
  answer.
