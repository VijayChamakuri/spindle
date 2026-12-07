#![cfg(loom)]

use loom::sync::mpsc;
use loom::thread;
use spindle_core::allocator::{AllocatorError, BlockAllocator};
use spindle_core::scheduler::{Request, Scheduler};

#[derive(Clone, Copy)]
enum Race {
    TerminalStep,
    BeforeAdmission,
    DuringShutdown,
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Finished,
    Cancelled,
    Shutdown,
}

#[derive(Debug, PartialEq, Eq)]
enum Delivery {
    Token(u32),
    Settled(Outcome),
}

enum Command {
    Submit(mpsc::Sender<Delivery>),
    Cancel,
    Shutdown,
}

fn settle(caller: &mut Option<mpsc::Sender<Delivery>>, outcome: Outcome) {
    caller
        .take()
        .expect("exactly one settlement")
        .send(Delivery::Settled(outcome))
        .unwrap();
}

fn model(race: Race) {
    loom::model(move || {
        let (commands, incoming) = mpsc::channel();
        let (delivery, result) = mpsc::channel();
        let (boundary, next_boundary) = mpsc::channel();

        let submission = commands.clone();
        let submitter = thread::spawn(move || submission.send(Command::Submit(delivery)).unwrap());
        let canceller = commands.clone();
        let cancelling = thread::spawn(move || {
            next_boundary.recv().unwrap();
            canceller.send(Command::Cancel).unwrap();
        });

        let owner = thread::spawn(move || {
            let mut engine = Scheduler::new(BlockAllocator::new(2, 16, 1).unwrap(), 1, 1).unwrap();
            let Command::Submit(delivery) = incoming.recv().unwrap() else {
                panic!("submission must cross the first boundary");
            };
            let mut caller = Some(delivery);
            engine
                .submit(Request {
                    id: 0,
                    prompt: vec![1],
                    max_new_tokens: 1,
                })
                .unwrap();
            match race {
                Race::TerminalStep => {
                    assert_eq!(engine.prefill().len(), 1);
                    boundary.send(()).unwrap();
                    thread::yield_now();
                    assert!(engine.accept(0, 2, false).is_some());
                    caller.as_ref().unwrap().send(Delivery::Token(2)).unwrap();
                    engine.finish_step();
                    settle(&mut caller, Outcome::Finished);
                    assert!(matches!(incoming.recv().unwrap(), Command::Cancel));
                    assert!(!engine.cancel(0));
                    assert_eq!(
                        engine.allocator().block_table(0),
                        Err(AllocatorError::DoubleFree(0))
                    );
                }
                Race::BeforeAdmission => {
                    boundary.send(()).unwrap();
                    assert!(matches!(incoming.recv().unwrap(), Command::Cancel));
                    assert!(engine.cancel(0));
                    settle(&mut caller, Outcome::Cancelled);
                    assert!(engine.prefill().is_empty());
                    assert_eq!(
                        engine.allocator().block_table(0),
                        Err(AllocatorError::Unknown(0))
                    );
                }
                Race::DuringShutdown => {
                    assert_eq!(engine.prefill().len(), 1);
                    boundary.send(()).unwrap();
                    for _ in 0..2 {
                        match incoming.recv().unwrap() {
                            Command::Cancel => {
                                if engine.cancel(0) {
                                    settle(&mut caller, Outcome::Cancelled);
                                }
                            }
                            Command::Shutdown => {
                                engine.abort_all();
                                if caller.is_some() {
                                    settle(&mut caller, Outcome::Shutdown);
                                }
                            }
                            Command::Submit(_) => unreachable!(),
                        }
                    }
                    assert_eq!(
                        engine.allocator().block_table(0),
                        Err(AllocatorError::DoubleFree(0))
                    );
                }
            }
            assert!(caller.is_none());
            engine.check_invariants();
            assert_eq!(engine.allocator().stats().blocks_free, 2);
        });

        submitter.join().unwrap();
        if matches!(race, Race::DuringShutdown) {
            commands.send(Command::Shutdown).unwrap();
        }
        if matches!(race, Race::TerminalStep) {
            assert_eq!(result.recv().unwrap(), Delivery::Token(2));
        }
        let Delivery::Settled(settled) = result.recv().unwrap() else {
            panic!("caller must receive a terminal result");
        };
        cancelling.join().unwrap();
        owner.join().unwrap();
        match race {
            Race::TerminalStep => assert_eq!(settled, Outcome::Finished),
            Race::BeforeAdmission => assert_eq!(settled, Outcome::Cancelled),
            Race::DuringShutdown => {
                assert!(matches!(settled, Outcome::Cancelled | Outcome::Shutdown))
            }
        }
    });
}

#[test]
fn cancel_during_terminal_step() {
    model(Race::TerminalStep);
}

#[test]
fn cancel_before_admission() {
    model(Race::BeforeAdmission);
}

#[test]
fn cancel_during_shutdown() {
    model(Race::DuringShutdown);
}
