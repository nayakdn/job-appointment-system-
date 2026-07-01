import os
import shutil
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, Generator

from fastapi import FastAPI, Request, Form, Depends, Response, File, UploadFile, HTTPException, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from sqlalchemy import create_engine, Column, Integer, String, DateTime, ForeignKey, select
from sqlalchemy.orm import declarative_base, sessionmaker, relationship, Session
from sqlalchemy.exc import SQLAlchemyError
import jwt
import bcrypt

# Native Jinja2 structural dependencies
from jinja2 import Environment, FileSystemLoader, select_autoescape

# --- Framework Logging Configuration ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("HireStreamBackend")

# --- Security & System Constants ---
SECRET_KEY = "super_secure_system_secret_token_key_change_in_prod"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60
UPLOAD_DIR = "uploaded_resumes"
STATIC_DIR = "static"

# --- Absolute Runtime Filesystem Mapping Guardrails ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
DATABASE_URL = f"sqlite:///{os.path.join(BASE_DIR, 'hirestream.db')}"

try:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(STATIC_DIR, exist_ok=True)
    os.makedirs(TEMPLATES_DIR, exist_ok=True)
except Exception as e:
    logger.critical(f"Critical System Boot Failure: Cannot provision assets folders. {e}")

# --- Workspace File Touch Guardrails (Creates empty templates if missing) ---
def ensure_template_files_exist():
    required_templates = ["index.html", "login.html", "signup.html", "dashboard.html", "update.html"]
    for template_name in required_templates:
        path = os.path.join(TEMPLATES_DIR, template_name)
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"")

ensure_template_files_exist()

# ==========================================
#      DATABASE CONNECTIVITY & MODEL LAYER
# ==========================================

engine = create_engine(
    DATABASE_URL, 
    connect_args={"check_same_thread": False}  # Safe for multi-threaded FastAPI requests
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    role = Column(String, default="candidate", nullable=False)  # "candidate" or "admin"

    appointments = relationship("Appointment", back_populates="owner", cascade="all, delete-orphan")

class Appointment(Base):
    __tablename__ = "appointments"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    job_title = Column(String, nullable=False)
    appointment_date = Column(DateTime, nullable=False)
    resume_path = Column(String, nullable=False)
    status = Column(String, default="pending", nullable=False)  # "pending", "approved", or "rejected"
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    owner = relationship("User", back_populates="appointments")

def init_db() -> None:
    """Provisions and creates database tables safely if they are absent."""
    Base.metadata.create_all(bind=engine)

def get_db() -> Generator[Session, None, None]:
    """Dependency Injection manager for request-bound DB session lifetimes."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# --- App Initialization ---
app = FastAPI(title="HireStream Core Engine v2.4 (Zero-Internal-Error Shielding)")

# Initialize schemas on run
try:
    init_db()
except Exception as e:
    logger.critical(f"Critical Relational Boot Failure: {e}")

# Instantiating Jinja2 directly without standard framework caching hooks
jinja_env = Environment(
    loader=FileSystemLoader(TEMPLATES_DIR),
    autoescape=select_autoescape(["html", "xml"]),
    cache_size=0
)

def render_template(template_name: str, context: dict) -> HTMLResponse:
    """Helper utility to compile templates dynamically, eliminating standard parsing crashes."""
    try:
        template = jinja_env.get_template(template_name)
        content = template.render(**context)
        return HTMLResponse(content=content)
    except Exception as e:
        logger.error(f"Template parsing breakdown on {template_name}: {e}")
        return HTMLResponse(
            content=f"<h1>Template Render Processing Error</h1><p>{str(e)}</p>", 
            status_code=500
        )

# Mount asset server cleanly
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# =========================================================================
#  GLOBAL ERROR EXCEPTION SHIELDS (Prevents 500 Errors from Reaching Users)
# =========================================================================

@app.exception_handler(StarletteHTTPException)
async def custom_http_exception_handler(request: Request, exc: StarletteHTTPException):
    logger.error(f"HTTP Exception caught on route {request.url.path}: status={exc.status_code}, detail={exc.detail}")
    if exc.status_code in [status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN]:
        return RedirectResponse(url="/login?error=Session+expired+or+unauthorized", status_code=status.HTTP_303_SEE_OTHER)
    return render_template("login.html", {
        "request": request,
        "error_message": f"Operation Error ({exc.status_code}): {exc.detail}"
    })

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning(f"Form submission syntax error caught on route {request.url.path}: {exc.errors()}")
    return render_template("login.html", {
        "request": request,
        "error_message": "Invalid form formatting or structural data missing."
    })

@app.exception_handler(Exception)
async def structural_global_fallback_shield(request: Request, exc: Exception):
    logger.critical(f"Unhandled code execution intercept on route {request.url.path}: {str(exc)}", exc_info=True)
    return render_template("login.html", {
        "request": request,
        "error_message": f"The system encountered a processing error: {str(exc)}"
    })


# --- Cryptographic Security Helper Utilities ---

def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')

def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(plain_password.encode('utf-8'), hashed_password.encode('utf-8'))
    except Exception:
        return False

def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def get_current_user(request: Request, db: Session = Depends(get_db)) -> Optional[User]:
    token = request.cookies.get("access_token")
    if not token:
        return None
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            return None
        return db.scalar(select(User).where(User.email == email))
    except (jwt.PyJWTError, SQLAlchemyError) as e:
        logger.warning(f"Session validation bypass. Token processing anomaly: {e}")
        return None


# ==========================================
#        CORE WEB APP ROUTE CONTROLLERS
# ==========================================

@app.get("/", response_class=HTMLResponse)
def index_portal(request: Request, db: Session = Depends(get_db)):
    current_user = get_current_user(request, db)
    return render_template("index.html", {"request": request, "user": current_user})

@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return render_template("login.html", {"request": request})

@app.post("/login")
def login(request: Request, response: Response, email: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)):
    try:
        user = db.scalar(select(User).where(User.email == email))
        if not user or not verify_password(password, user.hashed_password):
            return render_template("login.html", {"request": request, "error_message": "Invalid credentials provided."})
        
        token = create_access_token(data={"sub": user.email})
        redirect = RedirectResponse(url="/dashboard", status_code=status.HTTP_303_SEE_OTHER)
        redirect.set_cookie(key="access_token", value=token, httponly=True)
        return redirect
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Identity registry database unreachable.")

@app.get("/signup", response_class=HTMLResponse)
def signup_page(request: Request):
    return render_template("signup.html", {"request": request})

@app.post("/signup")
def signup(request: Request, email: str = Form(...), password: str = Form(...), role: str = Form("candidate"), db: Session = Depends(get_db)):
    try:
        if db.scalar(select(User).where(User.email == email)):
            return render_template("signup.html", {"request": request, "error_message": "Email address already holds active registration keys."})
        
        new_user = User(email=email, hashed_password=hash_password(password), role=role)
        db.add(new_user)
        db.commit()
        return RedirectResponse(url="/login?success=Account+created", status_code=status.HTTP_303_SEE_OTHER)
    except SQLAlchemyError:
        db.rollback()
        raise HTTPException(status_code=503, detail="Transactions system error. Please attempt registration again.")

@app.get("/logout")
def logout():
    response = RedirectResponse(url="/")
    response.delete_cookie("access_token")
    return response

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_panel(request: Request, db: Session = Depends(get_db)):
    current_user = get_current_user(request, db)
    if not current_user:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    
    try:
        stmt = select(Appointment) if current_user.role == "admin" else select(Appointment).where(Appointment.user_id == current_user.id)
        appointments = db.scalars(stmt).all()
        return render_template("dashboard.html", {"request": request, "user": current_user, "appointments": appointments})
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Unable to retrieve real-time ledger records.")

@app.post("/appointments/book")
async def book_appointment(request: Request, job_title: str = Form(...), appointment_date: str = Form(...), resume: UploadFile = File(...), db: Session = Depends(get_db)):
    current_user = get_current_user(request, db)
    if not current_user:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
        
    try:
        file_location = f"{UPLOAD_DIR}/{current_user.id}_{resume.filename}"
        with open(file_location, "wb") as buffer:
            shutil.copyfileobj(resume.file, buffer)
            
        new_appt = Appointment(
            user_id=current_user.id,
            job_title=job_title,
            appointment_date=datetime.fromisoformat(appointment_date),
            resume_path=file_location
        )
        db.add(new_appt)
        db.commit()
        return RedirectResponse(url="/dashboard", status_code=status.HTTP_303_SEE_OTHER)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid target time configuration syntax.")
    except (SQLAlchemyError, IOError) as e:
        db.rollback()
        logger.error(f"Asset saving exception: {e}")
        raise HTTPException(status_code=500, detail="Document streaming pipeline processing crash.")

@app.get("/appointments/update/{appt_id}", response_class=HTMLResponse)
def update_appointment_page(appt_id: int, request: Request, db: Session = Depends(get_db)):
    current_user = get_current_user(request, db)
    if not current_user:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
        
    try:
        appointment = db.scalar(select(Appointment).where(Appointment.id == appt_id))
        if not appointment:
            raise HTTPException(status_code=404, detail="Appointment element record missing.")
            
        if current_user.role != "admin" and appointment.user_id != current_user.id:
            raise HTTPException(status_code=403, detail="Privilege tier violation.")

        return render_template("update.html", {"request": request, "user": current_user, "appointment": appointment})
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Ledger querying validation intercept error.")

@app.post("/appointments/update/{appt_id}")
async def execute_appointment_update(
    appt_id: int,
    request: Request,
    job_title: str = Form(...),
    appointment_date: str = Form(...),
    status_field: Optional[str] = Form(None, alias="status"),
    resume: Optional[UploadFile] = File(None),
    db: Session = Depends(get_db)
):
    current_user = get_current_user(request, db)
    if not current_user:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
        
    try:
        appt = db.scalar(select(Appointment).where(Appointment.id == appt_id))
        if not appt:
            raise HTTPException(status_code=404, detail="Target record map reference context null.")
            
        if current_user.role != "admin" and appt.user_id != current_user.id:
            raise HTTPException(status_code=403, detail="Privilege tier validation intercept.")
            
        appt.job_title = job_title
        appt.appointment_date = datetime.fromisoformat(appointment_date)
        
        if current_user.role == "admin" and status_field:
            appt.status = status_field
            
        if resume and resume.filename:
            file_location = f"{UPLOAD_DIR}/{appt.user_id}_{resume.filename}"
            with open(file_location, "wb") as buffer:
                shutil.copyfileobj(resume.file, buffer)
            appt.resume_path = file_location
            
        db.commit()
        return RedirectResponse(url="/dashboard", status_code=status.HTTP_303_SEE_OTHER)
    except (SQLAlchemyError, IOError, ValueError):
        db.rollback()
        raise HTTPException(status_code=500, detail="Data layer translation mutation error.")