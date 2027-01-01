use super::glue;
use crate::error::{Error, Result};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, ThreadId};

type Job = Pin<Box<dyn Future<Output = ()>>>;

thread_local! {
    /// Who waits for each task of `mibri.js`.
    static WAKERS: RefCell<HashMap<u32, Waker>> = RefCell::default();
    /// The futures that [`Page::spawn`] was given, and the numbers of those that can
    /// go on.
    static JOBS: RefCell<HashMap<u64, Job>> = RefCell::default();
    static READY: RefCell<VecDeque<u64>> = const { RefCell::new(VecDeque::new()) };
    static LAST: Cell<u64> = const { Cell::new(0) };
    /// Whether jobs are being run further up the stack.
    static RUNNING: Cell<bool> = const { Cell::new(false) };
}

/// What `mibri.js` calls when a task has ended.
#[unsafe(no_mangle)]
extern "C" fn mibri_wake(task: u32) {
    let waker = WAKERS.with_borrow_mut(|wakers| wakers.remove(&task));
    if let Some(waker) = waker {
        waker.wake();
    }
}

/// The page, or the worker, that the program runs in.
#[derive(Debug)]
pub struct Page;

impl Page {
    /// Runs a future, piece by piece whenever it can go on. The first piece runs before
    /// this returns.
    ///
    /// This is for programs that have no other way to run futures; those of Mibri work
    /// with any.
    pub fn spawn(future: impl Future<Output = ()> + 'static) {
        let number = LAST.get() + 1;
        LAST.set(number);
        JOBS.with_borrow_mut(|jobs| jobs.insert(number, Box::pin(future)));
        Self::ready(number);
    }

    fn ready(number: u64) {
        READY.with_borrow_mut(|ready| ready.push_back(number));
        if RUNNING.replace(true) {
            return;
        }
        while let Some(number) = READY.with_borrow_mut(VecDeque::pop_front) {
            // (Not in the table while it runs: it may spawn others.)
            let Some(mut job) = JOBS.with_borrow_mut(|jobs| jobs.remove(&number)) else { continue };
            let waker = Waker::from(Arc::new(Number(number)));
            if job.as_mut().poll(&mut Context::from_waker(&waker)).is_pending() {
                JOBS.with_borrow_mut(|jobs| jobs.insert(number, job));
            }
        }
        RUNNING.set(false);
    }

    /// Lets the page go on until [`Page::rouse`], where the program was called by `run` of
    /// `mibri.js`.
    pub(crate) fn sleep() -> Result<()> {
        if glue::can_wait() == 0 {
            let message = "a page cannot wait for a GPU here: use the functions that end with `_async`, or call the program with `run` of `mibri.js`";
            return Err(Error::Unavailable(message.to_owned()));
        }
        glue::suspend();
        glue::resumed();
        Ok(())
    }

    /// Ends [`Page::sleep`].
    pub(crate) fn rouse() {
        glue::rouse();
    }
}

/// Wakes a job of [`Page::spawn`].
struct Number(u64);

impl Wake for Number {
    fn wake(self: Arc<Self>) {
        Page::ready(self.0);
    }
}

/// Something that `mibri.js` has started. Dropping it lets go of the result.
#[derive(Debug)]
pub struct Task {
    number: u32,
    /// Each thread is a worker with tasks of its own.
    thread: ThreadId,
}

impl Task {
    /// Takes over the task with a number that a function of `mibri.js` gave.
    pub fn new(number: u32) -> Self {
        Self { number, thread: thread::current().id() }
    }

    /// Waits for the end.
    pub async fn end(&self) -> Result<()> {
        Ending(self).await
    }

    /// The number that the task gave, or the length of its text or bytes.
    pub fn value(&self) -> u32 {
        glue::task_value(self.number)
    }

    /// Copies the bytes that the task gave.
    pub fn take(&self, data: &mut [u8]) {
        // SAFETY: `mibri.js` writes no more than these bytes.
        unsafe { glue::task_take(self.number, data.as_mut_ptr(), data.len()) };
    }

    /// The text that the task gave.
    pub fn text(&self) -> String {
        let mut text = vec![0; self.value() as usize];
        self.take(&mut text);
        String::from_utf8_lossy(&text).into_owned()
    }
}

impl Drop for Task {
    fn drop(&mut self) {
        if thread::current().id() == self.thread {
            WAKERS.with_borrow_mut(|wakers| wakers.remove(&self.number));
            glue::task_drop(self.number);
        }
    }
}

struct Ending<'a>(&'a Task);

impl Future for Ending<'_> {
    type Output = Result<()>;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Result<()>> {
        let task = self.0;
        if thread::current().id() != task.thread {
            return Poll::Ready(Err(Error::Unavailable("work of a browser goes on in the thread that started it alone".to_owned())));
        }
        // (The numbers are those of `mibri.js`.)
        Poll::Ready(match glue::task_state(task.number) {
            0 => {
                WAKERS.with_borrow_mut(|wakers| wakers.insert(task.number, context.waker().clone()));
                return Poll::Pending;
            }
            1 => Ok(()),
            2 => Err(Error::Invalid(task.text())),
            3 => Err(Error::Unavailable(task.text())),
            4 => Err(Error::Compile(task.text())),
            5 => Err(Error::OutOfMemory(task.text())),
            _ => Err(Error::DeviceLost(task.text())),
        })
    }
}
