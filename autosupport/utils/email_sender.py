"""
AutoSupport — Email Sender Module
===================================
Sends generated support replies via SMTP using stdlib smtplib.
No extra pip dependencies required.

Supports:
  - Gmail  (SSL, port 465)  — use an App Password, not your account password.
  - Outlook / Office 365 (STARTTLS, port 587)
  - Custom SMTP servers

Usage:
    from utils.email_sender import send_reply_email
    result = send_reply_email(
        to          = "customer@example.com",
        subject     = "Re: Your Support Request [TKT-XXXXXXXX]",
        body        = reply_text,
        smtp_cfg    = {
            "host":     "smtp.gmail.com",
            "port":     465,
            "user":     "support@yourcompany.com",
            "password": "your-app-password",
            "use_ssl":  True,   # True → SSL (port 465), False → STARTTLS (port 587)
        },
    )
    # result: {"success": True, "error": None}
"""

import smtplib
import ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
#  Main send function
# ─────────────────────────────────────────────────────────────────────────────

def send_reply_email(
    to: str,
    subject: str,
    body: str,
    smtp_cfg: dict,
) -> dict:
    """
    Send an email via SMTP.

    Args:
        to        : Recipient email address.
        subject   : Email subject line.
        body      : Plain-text body (support reply text).
        smtp_cfg  : Dict with keys: host, port, user, password, use_ssl.

    Returns:
        dict with keys:
            success : bool
            error   : str | None
    """
    host     = smtp_cfg.get("host", "").strip()
    port     = int(smtp_cfg.get("port", 465))
    user     = smtp_cfg.get("user", "").strip()
    password = smtp_cfg.get("password", "")
    use_ssl  = smtp_cfg.get("use_ssl", True)

    # ── Validation ─────────────────────────────────────────────────────────
    if not all([host, user, password, to]):
        return {
            "success": False,
            "error": "Incomplete SMTP configuration. Please fill in all fields.",
        }

    # ── Build MIME message ──────────────────────────────────────────────────
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = user
    msg["To"]      = to

    # Plain-text part
    msg.attach(MIMEText(body, "plain", "utf-8"))

    # HTML part — same content, lightly formatted
    html_body = _to_html(body)
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    # ── Send ────────────────────────────────────────────────────────────────
    try:
        ctx = ssl.create_default_context()
        if use_ssl:
            # SSL from the start (port 465)
            with smtplib.SMTP_SSL(host, port, context=ctx, timeout=15) as server:
                server.login(user, password)
                server.sendmail(user, to, msg.as_string())
        else:
            # STARTTLS upgrade (port 587)
            with smtplib.SMTP(host, port, timeout=15) as server:
                server.ehlo()
                server.starttls(context=ctx)
                server.ehlo()
                server.login(user, password)
                server.sendmail(user, to, msg.as_string())

        return {"success": True, "error": None}

    except smtplib.SMTPAuthenticationError:
        return {
            "success": False,
            "error": (
                "SMTP authentication failed. "
                "For Gmail, use an App Password (not your account password). "
                "Enable 2FA and visit myaccount.google.com/apppasswords."
            ),
        }
    except smtplib.SMTPConnectError as e:
        return {"success": False, "error": f"Could not connect to SMTP server: {e}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
#  Config validator (used by UI to disable button early)
# ─────────────────────────────────────────────────────────────────────────────

def is_smtp_configured(smtp_cfg: dict, recipient: str) -> bool:
    """Return True if all required SMTP fields are filled in."""
    required = ["host", "user", "password"]
    return (
        all(smtp_cfg.get(k, "").strip() for k in required)
        and bool(recipient.strip())
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _to_html(plain_text: str) -> str:
    """
    Convert plain reply text to a minimal branded HTML email.
    Bold **text** markers are converted to <strong> tags.
    """
    import re

    # Escape HTML special chars first
    safe = (
        plain_text
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )

    # Convert **bold** to <strong>
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)

    # Paragraphs from double newlines
    paragraphs = safe.split("\n\n")
    body_html = "".join(f"<p>{p.replace(chr(10), '<br>')}</p>" for p in paragraphs)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #f8fafc;
          color: #1e293b; margin: 0; padding: 0; }}
  .wrapper {{ max-width: 620px; margin: 32px auto; background: #ffffff;
              border-radius: 12px; box-shadow: 0 2px 12px rgba(0,0,0,0.08);
              overflow: hidden; }}
  .header {{ background: linear-gradient(135deg, #6366f1, #8b5cf6);
             padding: 20px 32px; }}
  .header h1 {{ color: #ffffff; font-size: 18px; margin: 0; font-weight: 700; }}
  .header p {{ color: rgba(255,255,255,0.8); font-size: 13px; margin: 4px 0 0; }}
  .body {{ padding: 28px 32px; font-size: 14px; line-height: 1.7; color: #334155; }}
  .footer {{ background: #f1f5f9; padding: 16px 32px;
             font-size: 12px; color: #94a3b8; text-align: center; }}
</style>
</head>
<body>
<div class="wrapper">
  <div class="header">
    <h1>⚡ TechFlow Support</h1>
    <p>Automated Support Reply — AutoSupport AI</p>
  </div>
  <div class="body">
    {body_html}
  </div>
  <div class="footer">
    This reply was generated by AutoSupport AI. &nbsp;|&nbsp;
    TechFlow Inc. &nbsp;|&nbsp; support@techflow.io
  </div>
</div>
</body>
</html>"""
